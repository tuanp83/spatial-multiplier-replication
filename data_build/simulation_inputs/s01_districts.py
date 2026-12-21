"""Dựng mẫu huyện theo Tổng điều tra 2019 (không dùng số liệu Wikipedia).
Đơn vị: đa giác geoBoundaries ADM2 gộp theo đơn vị cấp huyện (districts_geo.pkl, 687 đơn vị).
Dân số: Biểu 1 TĐT 01/4/2019 (TCTK), cộng các huyện TĐT có đa giác nằm trọn trong đơn vị. Diện tích: diện tích đa giác (EPSG:6933).
Lọc: bỏ đảo, bỏ đơn vị chứa đa giác thuộc tỉnh khác (lỗi ghép tên), bỏ đơn vị thiếu RWI, bỏ đơn vị không có láng giềng.
Ra (data/simulation_inputs/): don_vi.csv, don_vi.gpkg, W.npz, ghep_tdt_don_vi.csv"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import pandas as pd, geopandas as gpd, numpy as np, scipy.sparse as sp, warnings; warnings.filterwarnings("ignore")
R='../../data/raw/'; G=R+'districts/'; T=R+'census2019/'
os.makedirs('../../data/simulation_inputs',exist_ok=True)
g=gpd.GeoDataFrame(pd.read_pickle(G+'districts_geo.pkl'),geometry='geometry',crs=4326).reset_index(drop=True)
cv=pd.read_csv(R+'districts/vn_districts_all687.csv')
assert len(cv)==len(g) and (cv.name.values==g.name.values).all() and (cv.province.values==g.province.values).all()
for c in ['built_share_2010','built_share_2020','rwi_mean']: g[c]=cv[c].values
c=pd.read_csv(T+'tdt2019_huyen.csv')
a2=gpd.read_file(G+'adm2.geojson').to_crs(6933); a2['tdt']=pd.read_pickle(T+'adm2_tdt.pkl').tdt.values
g6=g.to_crs(6933); g['dien_tich_km2']=g6.area/1e6
ov=gpd.overlay(a2.reset_index().rename(columns={'index':'a'})[['a','geometry']],g6.reset_index().rename(columns={'index':'u'})[['u','geometry']],how='intersection',keep_geom_type=True)
ov['ar']=ov.area; sh=ov.groupby(['a','u']).ar.sum().reset_index(); sh['frac']=sh.ar/a2.area.loc[sh.a].values
best=sh.sort_values('frac').groupby('a').tail(1)
assert ((best.frac<0.02)|(best.frac>0.98)).all(), 'co da giac bi cat'
best=best[best.frac>0.98]
rows=[];pop=np.zeros(len(g));popu=np.zeros(len(g));tinh=[set() for _ in range(len(g))]
for _,r in best.iterrows():
    ids=a2.loc[int(r.a),'tdt']; pop[int(r.u)]+=c.loc[ids,'tong'].sum(); popu[int(r.u)]+=c.loc[ids,'thanh_thi'].sum(); tinh[int(r.u)]|=set(c.loc[ids,'tinh'])
    for k in ids: rows.append(dict(don_vi=int(r.u),ten_don_vi=g.name[int(r.u)],tinh_don_vi=g.province[int(r.u)],tdt_tinh=c.tinh[k],tdt_loai=c.loai[k],tdt_ten=c.ten[k],tdt_dan_so=int(c.tong[k])))
g['dan_so_2019']=pop; g['dan_so_thanh_thi_2019']=popu; g['so_tinh_tdt']=[len(s) for s in tinh]
ISL={"Hoàng Sa","Trường Sa","Bạch Long Vĩ","Cồn Cỏ","Phú Quý","Côn Đảo","Lý Sơn","Kiên Hải","Cô Tô","Cát Hải","Vân Đồn","Phú Quốc"}
keep=(g.dan_so_2019>0)&g.rwi_mean.notna()&(~g.name.isin(ISL))&(g.so_tinh_tdt==1)
print('687 don vi | dan so=0:',(g.dan_so_2019==0).sum(),'| thieu RWI:',g.rwi_mean.isna().sum(),'| dao:',g.name.isin(ISL).sum(),'| nhieu tinh:',g.loc[g.so_tinh_tdt>1,['name','province']].values.tolist())
d=g[keep].reset_index(drop=True)
def queen(dd):
    geo=dd.geometry.buffer(0).values; si=dd.sindex; rr,cc=[],[]
    for i in range(len(dd)):
        for j in si.query(geo[i],predicate='intersects'):
            if j!=i: rr.append(i);cc.append(j)
    return sp.csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(dd),len(dd)))
A=queen(d); iso=np.where(A.sum(1).A1==0)[0]; print('khong lang gieng:',d.loc[iso,['name','province']].values.tolist())
d=d.drop(index=iso).reset_index(drop=True); A=queen(d); A.data[:]=1
W=sp.diags(1/A.sum(1).A1)@A
d['log_mat_do']=np.log(d.dan_so_2019/d.dien_tich_km2)
d['log_built_2020']=np.log(d.built_share_2020+1e-4); d['log_built_2010']=np.log(d.built_share_2010+1e-4)
rng=np.random.default_rng(2026); n=len(d); perm=rng.permutation(n); d['train']=np.isin(np.arange(n),perm[:int(0.2*n)])
cols=['name','province','dan_so_2019','dan_so_thanh_thi_2019','dien_tich_km2','log_mat_do','built_share_2010','built_share_2020','log_built_2010','log_built_2020','rwi_mean','train']
d[cols].to_csv('../../data/simulation_inputs/don_vi.csv',index_label='row'); gpd.GeoDataFrame(d[cols],geometry=d.geometry.values,crs=4326).to_file('../../data/simulation_inputs/don_vi.gpkg',driver='GPKG')
sp.save_npz('../../data/simulation_inputs/W.npz',sp.csr_matrix(W))
m=pd.DataFrame(rows); m=m[m.don_vi.isin(g.index[keep])]; m.to_csv('../../data/simulation_inputs/ghep_tdt_don_vi.csv',index=False)
print('n =',n,'| so cap lang gieng',A.nnz,'| tong dan so',int(d.dan_so_2019.sum()),'| huan luyen',d.train.sum())
print('so huyen TDT trong mau:',len(m[m.ten_don_vi.isin(d.name)]))
