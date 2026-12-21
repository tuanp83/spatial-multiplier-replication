"""Trích Biểu 1, Kết quả toàn bộ Tổng điều tra dân số và nhà ở 01/4/2019 (TCTK): dân số theo huyện.
Ra: tdt2019_huyen.csv (tinh, loai, ten, tong, thanh_thi, nong_thon) và tdt2019_tinh_bieu1.csv."""
import sys, re, csv, fitz
PDF=sys.argv[1]; d=fitz.open(PDF)
num=re.compile(r'^(-|[0-9]{1,3}( [0-9]{3})*)$')
def v(s): return 0 if s=='-' else int(s.replace(' ',''))
lines=[]
for p in range(9,43):
    t=d[p].get_text()
    if 'Table 1' not in t: continue
    body=t.split('Female',3)[-1]
    lines+=[l.strip() for l in body.split('\n') if l.strip()]
rows=[];i=0
while i<len(lines):
    lab=lines[i]
    if num.match(lab): i+=1; continue
    if lab in ('Thành phố - City','Quận - Quarter','Huyện - District','Thị xã - Town') and i+1<len(lines) and not num.match(lines[i+1]):
        lab=lab+' '+lines[i+1]; i+=1
    vals=[];j=i+1
    while j<len(lines) and num.match(lines[j]) and len(vals)<9: vals.append(v(lines[j])); j+=1
    if len(vals)==9: rows.append((lab,vals)); i=j
    else: print('BO QUA:',lab,vals,file=sys.stderr); i=j if j>i+1 else i+1
KIND=[('Quận - Quarter','quận'),('Huyện - District','huyện'),('Thị xã - Town','thị xã'),('Thành phố - City','thành phố')]
prov=None;out=[];provs=[]
for lab,vals in rows:
    if lab.startswith('TOÀN QUỐC'): continue
    k=None
    for pre,kk in KIND:
        if lab.startswith(pre): k=kk; name=lab[len(pre):].strip(); break
    if k is None or (k=='thành phố' and name.isupper()) or name.isupper():
        prov=name if k else lab.strip(); provs.append((prov,vals[0],vals[3])); continue
    out.append(dict(tinh=prov,loai=k,ten=name,tong=vals[0],thanh_thi=vals[3],nong_thon=vals[6]))
import os; RAW=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data','raw'); os.makedirs(RAW,exist_ok=True)
with open(os.path.join(RAW,'tdt2019_huyen.csv'),'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
with open(os.path.join(RAW,'tdt2019_tinh_bieu1.csv'),'w',newline='') as f:
    w=csv.writer(f);w.writerow(['tinh','tong','thanh_thi']);w.writerows(provs)
# tự kiểm: tổng huyện = tổng tỉnh
import collections
s=collections.Counter()
for r in out: s[r['tinh']]+=r['tong']
bad=[(p,t,s[p]) for p,t,_ in provs if s[p]!=t]
print('so tinh',len(provs),'so huyen',len(out),'tong',sum(r['tong'] for r in out),'tinh lech:',bad)
