"""Frozen physical codebook v1. Fixed literal code lengths, no semantic or
learned embedding. All legal Unicode scalars, including NUL, are reversible.
Nonliteral characters use ESC plus 21-bit ordinal with surrogates removed.
Frames are 24 bits; physical validity is separate from the code itself."""
import hashlib,json
import torch
ESC=0x110000
FRAME=24
DATA=24
TAIL=5
WIRE=1+DATA+TAIL
VERSION='alpha-physical-prefix-v1'
LENGTHS={8220: 8, 8221: 8, 12290: 3, 19968: 7, 19978: 8, 19979: 9, 19981: 7, 20010: 9, 20013: 10, 20040: 7, 20063: 9, 20070: 8, 20102: 8, 20142: 9, 20154: 10, 20160: 7, 20197: 10, 20320: 7, 20808: 10, 20877: 9, 20986: 9, 21018: 9, 21035: 9, 21040: 10, 21152: 10, 21253: 9, 21335: 10, 21435: 8, 21482: 10, 21487: 10, 21491: 9, 21507: 9, 21527: 8, 21548: 9, 21578: 10, 21738: 9, 21917: 8, 22238: 8, 22312: 7, 22768: 9, 22797: 8, 22823: 9, 22825: 8, 22909: 8, 22920: 9, 23376: 8, 23398: 9, 23433: 9, 23478: 10, 23545: 5, 23567: 8, 23665: 8, 24038: 9, 24110: 10, 24212: 10, 24565: 8, 24605: 5, 24819: 7, 24847: 5, 25105: 4, 25151: 10, 25163: 10, 25913: 9, 26089: 9, 26143: 9, 26159: 5, 26202: 9, 26376: 10, 26377: 7, 26469: 9, 26479: 10, 26524: 9, 27700: 8, 27713: 10, 27809: 5, 28023: 9, 29031: 9, 29240: 9, 29399: 9, 29616: 9, 29992: 10, 30333: 7, 30340: 5, 30424: 9, 30475: 9, 30528: 8, 30561: 10, 30701: 10, 31859: 9, 32418: 9, 32440: 10, 33394: 7, 33457: 9, 33590: 9, 34920: 5, 35201: 6, 35265: 8, 35828: 6, 35831: 7, 35835: 8, 35874: 8, 36319: 8, 36710: 9, 36793: 8, 36798: 5, 36824: 9, 36825: 9, 36848: 9, 36941: 10, 37324: 8, 37325: 10, 38376: 9, 38382: 9, 38388: 9, 38632: 9, 38754: 8, 39068: 9, 39184: 9, 39277: 9, 39532: 9, 40060: 9, 40479: 9, 40517: 9, 40644: 9, 40657: 8, 65292: 6, 65306: 4, 65311: 6, 1114112: 3}
TABLE_SHA=hashlib.sha256(json.dumps(LENGTHS,sort_keys=True,separators=(',',':')).encode()).hexdigest()
ENC={};DEC={};code=0;last=0
for value,length in sorted(LENGTHS.items(),key=lambda kv:(kv[1],kv[0])):
    code <<= length-last
    if code>=1<<length:raise ValueError('invalid prefix lengths')
    bits=tuple((code>>i)&1 for i in range(length-1,-1,-1))
    ENC[value]=bits;DEC[bits]=value;last=length;code+=1
PREFIXES={key[:i] for key in DEC for i in range(1,len(key))}
MAX_SCALAR=0x110000-0x800
def scalar_index(value):
    if not 0<=value<0x110000 or 0xD800<=value<=0xDFFF:raise ValueError('invalid Unicode scalar')
    return value-(0x800 if value>=0xE000 else 0)
def expand_index(index):
    if not 0<=index<MAX_SCALAR:raise ValueError('invalid escaped scalar')
    return index+(0x800 if index>=0xD800 else 0)
def encode_bits(text):
    stream=[]
    for char in text:
        value=ord(char);index=scalar_index(value)
        if value in ENC:stream.extend(ENC[value])
        else:
            stream.extend(ENC[ESC]);stream.extend((index>>i)&1 for i in range(20,-1,-1))
    return stream
def decode_bits(stream):
    stream=list(stream);i=0;text=[]
    while i<len(stream):
        key=()
        while i<len(stream):
            key+= (int(stream[i]),);i+=1
            if key in DEC:break
            if key not in PREFIXES:raise ValueError('invalid physical prefix')
        if key not in DEC:raise ValueError('truncated physical prefix')
        value=DEC[key]
        if value==ESC:
            if i+21>len(stream):raise ValueError('truncated scalar escape')
            index=0
            for v in stream[i:i+21]: index=2*index+int(v)
            value=expand_index(index);i+=21
        text.append(chr(value))
    return ''.join(text)
def target(text,like):
    seq=encode_bits(text);n=(len(seq)+FRAME-1)//FRAME
    x=like.new_zeros((n,FRAME));mask=torch.zeros((n,FRAME),device=like.device,dtype=torch.bool)
    if seq:
        x.flatten()[:len(seq)]=like.new_tensor(seq);mask.flatten()[:len(seq)]=True
    return x,mask,len(seq)
def frame_field(frames,valid):
    a=(2*frames-1)*valid.to(frames)
    a=a.reshape(*a.shape[:-1],12,2);mask=valid.reshape(*valid.shape[:-1],12,2)
    b=a.roll(7,dims=-2);bmask=mask.roll(7,dims=-2)
    return torch.cat((a,b),-2).flatten(-2),torch.cat((mask,bmask),-2).flatten(-2)
def packet(texts,like):
    encoded=[target(t,like) for t in texts]
    lengths=torch.tensor([len(a) for a,_,_ in encoded],device=like.device,dtype=torch.long)
    values=like.new_zeros((len(texts),max(1,int(lengths.max())),48))
    valid=torch.zeros_like(values,dtype=torch.bool)
    for i,(a,mask,_) in enumerate(encoded):
        p,m=frame_field(a,mask);values[i,:len(a)]=p;valid[i,:len(a)]=m
    return values,lengths,valid
def drive_packet(text,like):
    frames,mask,L=target(text,like);n=len(frames)
    bits=torch.zeros((n+1,WIRE),device=like.device,dtype=torch.bool)
    if n:
        bits[:n,0]=True;bits[:n,1:25]=frames.bool()
        tail=(L-1)%FRAME
        bits[n-1,25:]=torch.tensor([(tail>>i)&1 for i in range(5)],device=like.device,dtype=torch.bool)
    return bits
def boundary(bits):
    ends=(~bits[:,0]).nonzero().flatten();n=int(ends[0]) if len(ends) else len(bits)
    if not n:return n,0,bool(len(ends)),True
    tail=int((bits[n-1,25:].long()<<torch.arange(5,device=bits.device)).sum())+1
    return n,min(tail,FRAME),bool(len(ends)),tail<=FRAME
def transduce(bits):
    if bits.ndim!=2 or bits.shape[1]!=WIRE or bits.dtype!=torch.bool:raise ValueError('mouth requires physical Boolean drive packet')
    n,tail,ended,valid=boundary(bits)
    if not n:return '',ended,True,bits
    seq=bits[:n,1:25].flatten().tolist()[:(n-1)*FRAME+tail]
    try:text=decode_bits(seq) if valid else '�'
    except ValueError:text='�';valid=False
    return text,ended,valid,bits
