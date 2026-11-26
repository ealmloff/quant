"""Check the packed Gate transformer and byte decoder independently."""
import argparse
import ast
import re
import struct
from pathlib import Path

import numpy as np
import torch

from piece_control import Vocabulary


class Reference:
    def __init__(self, checkpoint, pieces, context=False, outputs=None):
        with (checkpoint if hasattr(checkpoint, 'read') else open(checkpoint, 'rb')) as f:
            assert f.readline() == b'BGATES1\n'
            header = f.readline().decode()
            d, layers, heads, mh, t, rule, hw, dr, ls, wi = map(int, header.split()[:10])
            assert layers > 0 and (t, rule, dr) == (32, 0, 0)
            self.context=context
            self.heads, self.d = heads, d
            self.lags = ast.literal_eval(re.search(r'lags: (\[[^\]]*\])', header)[1])
            assert 'max_order: 1,' in header
            self.scale = struct.unpack('<d',ls.to_bytes(8,'little'))[0] / (hw*64)**0.5
            signature=bytes(ast.literal_eval(header[header.rfind('} ')+2:].split(' best-key')[0]))
            self.channels,self.previous=0,False
            if signature[-6:-2]==b'ACH1':
                self.channels,self.previous=signature[-2:]
            if signature[-6:-2] == b'ACH1':
                signature = signature[:-6]
            assert int.from_bytes(signature[-8:], 'little') == pieces.signature
            self.best = 'best-key' in header
            n_in = int(re.search(r'vocabulary: (\d+)', header).group(1))
            v = outputs if context else len(pieces.words)
            assert n_in == (pieces.size if context else v+1)
            def bits(rows, cols):
                assert f.read(8) == bytes(8)
                raw = np.frombuffer(f.read(rows*cols//8),dtype=np.uint8)
                # SGEMM accumulates these small integer sign sums exactly.
                assert cols < 2**24
                return np.unpackbits(raw,bitorder='little').reshape(rows,cols).astype(np.float32)*2-1
            def ints(n):
                return np.frombuffer(f.read(n*4),dtype='<i4')
            self.emb = bits(n_in, d)
            self.head = bits(v, hw*64)
            self.bias = ints(v)
            def projection(rows,cols):
                packed=bits(rows,wi*64)
                if wi*64==cols:
                    return packed
                dense=np.zeros((rows,cols),dtype=np.float32)
                for row in range(rows):
                    start=(row//64)*wi*64
                    dense[row,(start+np.arange(wi*64))%cols]=packed[row]
                return dense
            self.blocks = []
            for _ in range(layers):
                matrices = [projection(3*d,d), projection(2*d,d), projection(mh*d,d),
                            projection(2*d,mh*d) if mh==1 else bits(2*d,mh*d)]
                thresholds = [ints(len(w)) for w in matrices]
                self.blocks.append((*matrices, thresholds, ints(heads*(t+1))))
            self.proj = self.proj_th = None
            if f.peek(1):
                self.proj = bits(hw*64,d)
                self.proj_th = ints(hw*64)
            assert not f.read()

    def __call__(self, inputs):
        def sign(x):
            return np.where(x>=0,1,-1).astype(np.float32)
        ids = inputs.numpy()[0]
        pos = np.arange(len(ids))
        x = np.concatenate([self.emb[ids[np.maximum(pos-lag,0)],i*64:(i+1)*64]
                            for i,lag in enumerate(self.lags)], axis=1)
        n,d = x.shape
        for qkv, ao, m1, m2, th, offsets in self.blocks:
            q,k,v = sign(x @ qkv.T + th[0]).reshape(n,3,self.heads,-1).transpose(1,2,0,3)
            distance = np.arange(n)[:,None]-np.arange(n)
            scores = (q @ k.transpose(0,2,1) +
                      offsets[self.heads:].reshape(self.heads,32)[:,distance.clip(min=0)] -
                      offsets[:self.heads,None,None])
            scores[:,distance<0] = -2**30
            if self.previous:
                positions=np.arange(1,n)
                scores[:,positions,positions]=-2**30
            selected = scores>0
            if self.best:
                h,p=np.where(~selected.any(axis=-1))
                j=n-1-scores[h,p,::-1].argmax(axis=-1)
                selected[h,p,j]=True
            att = sign(selected.astype(np.float32) @ v).transpose(1,0,2).reshape(n,d)
            val,gate=np.split(sign(att @ ao.T+th[1]),2,axis=1)
            if self.channels:
                gate.reshape(n,-1,64)[:,:,:self.channels]=1
            x=np.where(gate>0,val,x)
            val,gate=np.split(sign(sign(x @ m1.T+th[2]) @ m2.T+th[3]),2,axis=1)
            x=np.where(gate>0,val,x)
        if self.proj is not None:
            x=sign(x @ self.proj.T+self.proj_th)
        assert np.all((x==1)|(x==-1))
        stream=x if self.context else x[-1:]
        return torch.from_numpy(((stream @ self.head.T+self.bias)*self.scale)[None])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('vocab',type=Path)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('rows',type=Path)
    p.add_argument('--count',type=int,default=16)
    a=p.parse_args()
    torch.set_num_threads(1)
    vocab=Vocabulary(a.vocab)
    model=Reference(a.checkpoint,vocab)
    raw=Path('input.txt').read_bytes()
    starts,expect=np.loadtxt(a.rows,max_rows=a.count,ndmin=2).T
    actual=vocab.score(model,raw[len(raw)*9//10:],starts.astype(int))
    np.testing.assert_allclose(actual,expect,rtol=0,atol=1e-8)
    print(f'{len(starts)} window losses reproduced')
