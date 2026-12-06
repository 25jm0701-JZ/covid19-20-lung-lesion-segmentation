import argparse, csv, gzip, json, struct, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
DTYPES={2:np.uint8,4:np.int16,8:np.int32,16:np.float32,64:np.float64,256:np.int8,512:np.uint16,768:np.uint32}

def header_and_data(path):
    with gzip.open(path,'rb') as f: blob=f.read()
    if len(blob)<352: raise ValueError(f'Invalid NIfTI: {path}')
    endian='<' if struct.unpack_from('<i',blob,0)[0]==348 else '>'
    dims=struct.unpack_from(endian+'8h',blob,40)[1:4]
    datatype=struct.unpack_from(endian+'h',blob,70)[0]
    offset=int(struct.unpack_from(endian+'f',blob,108)[0])
    slope=struct.unpack_from(endian+'f',blob,112)[0]
    intercept=struct.unpack_from(endian+'f',blob,116)[0]
    pix=struct.unpack_from(endian+'8f',blob,76)
    qcode=struct.unpack_from(endian+'h',blob,252)[0]
    scode=struct.unpack_from(endian+'h',blob,254)[0]
    if datatype not in DTYPES: raise ValueError(f'Unsupported NIfTI datatype {datatype}: {path}')
    dtype=np.dtype(endian+np.dtype(DTYPES[datatype]).str[1:])
    a=np.frombuffer(blob,dtype=dtype,count=int(np.prod(dims)),offset=offset).reshape(dims,order='F')
    if slope not in (0,1) or intercept: a=a.astype(np.float32)*(slope if slope else 1)+intercept
    return a, (float(pix[1]),float(pix[2]),float(pix[3])), endian, qcode, scode

def axis_codes(h,endian,qcode,scode):
    if scode:
        a=struct.unpack_from(endian+'12f',h,280)
        cols=[[a[r*4+c] for r in range(3)] for c in range(3)]
    elif qcode:
        b,c,d=struct.unpack_from(endian+'3f',h,256); a=(max(0,1-b*b-c*c-d*d))**0.5
        R=[[a*a+b*b-c*c-d*d,2*(b*c-a*d),2*(b*d+a*c)],
           [2*(b*c+a*d),a*a+c*c-b*b-d*d,2*(c*d-a*b)],
           [2*(b*d-a*c),2*(c*d+a*b),a*a+d*d-c*c-b*b]]
        pd=struct.unpack_from(endian+'8f',h,76); fac=-1 if pd[0]<0 else 1
        cols=[[R[r][j]*(fac if j==2 else 1) for r in range(3)] for j in range(3)]
    else: raise ValueError('No qform/sform orientation in '+str(h))
    # qform columns are unit vectors; sform columns also contain voxel spacing.
    # Normalize both to direction cosines before checking axis alignment.
    cols=[[v/(sum(x*x for x in col)**0.5) for v in col] for col in cols]
    out=[]; used=set()
    for col in cols:
        k=max(range(3),key=lambda i:abs(col[i]))
        if abs(col[k])<0.9 or k in used: raise ValueError('Non-cardinal or ambiguous orientation; needs medical image library')
        used.add(k); out.append((k, col[k]>0))
    return out

def orient_ras(a, codes):
    # Move any voxel axis onto its corresponding world axis, then flip to RAS.
    world_axes=[None]*3
    for voxel_axis,(world_axis,positive) in enumerate(codes):
        world_axes[world_axis]=np.flip(a,axis=voxel_axis) if not positive else a
        # flip applied above is corrected by transposing below via tracking orientation
    # Simpler permutation/flips in voxel order: dataset files use x,y,z axes; reorder so output axes are R,A,S.
    perm=[next(j for j,(w,p) in enumerate(codes) if w==k) for k in range(3)]
    b=np.transpose(a,perm)
    for out_axis,k in enumerate(range(3)):
        voxel_axis=perm[out_axis]
        positive=codes[voxel_axis][1]
        if not positive: b=np.flip(b,axis=out_axis)
    return b

def read_header(path):
    with gzip.open(path,'rb') as f: h=f.read(352)
    endian='<' if struct.unpack_from('<i',h,0)[0]==348 else '>'
    q=struct.unpack_from(endian+'h',h,252)[0]; s=struct.unpack_from(endian+'h',h,254)[0]
    return h,endian,q,s

parser=argparse.ArgumentParser(description='Apply the shared split and preprocessing to downloaded COVID-19-20 NIfTI files.')
parser.add_argument('--train-dir',type=Path,default=ROOT/'Train',help='Downloaded Hugging Face Train folder containing flat CT/mask pairs.')
parser.add_argument('--output-dir',type=Path,default=ROOT,help='Folder in which preprocessed_2d_seed42 will be created.')
parser.add_argument('--manifest',type=Path,default=ROOT/'split_seed42.csv',help='Shared split_seed42.csv file.')
parser.add_argument('--config',type=Path,default=ROOT/'preprocess_config.json',help='Shared machine-readable preprocessing settings.')
args=parser.parse_args()
with args.config.open(encoding='utf-8') as f: PREPROCESS_CONFIG=json.load(f)
WINDOW=tuple(float(x) for x in PREPROCESS_CONFIG['hu_window_hu'])
TARGET=tuple(int(x) for x in PREPROCESS_CONFIG['target_size_xy'])
if len(WINDOW)!=2 or WINDOW[0]>=WINDOW[1]: raise ValueError('Invalid hu_window_hu in preprocessing config')
if len(TARGET)!=2 or min(TARGET)<=0: raise ValueError('Invalid target_size_xy in preprocessing config')
if PREPROCESS_CONFIG.get('keep_all_slices') is not True: raise ValueError('This v1 script must retain every axial slice')
if PREPROCESS_CONFIG.get('resample_physical_spacing') is not False: raise ValueError('This v1 script does not resample physical spacing')
ct_interpolation={'bilinear':Image.Resampling.BILINEAR}.get(PREPROCESS_CONFIG.get('ct_resize_interpolation'))
mask_interpolation={'nearest':Image.Resampling.NEAREST}.get(PREPROCESS_CONFIG.get('mask_resize_interpolation'))
if ct_interpolation is None or mask_interpolation is None: raise ValueError('Unsupported interpolation in preprocessing config')
OUT=args.output_dir.resolve()/'preprocessed_2d_seed42'
OUT.mkdir(parents=True,exist_ok=True)
with args.manifest.open(encoding='utf-8-sig',newline='') as f: manifest=list(csv.DictReader(f))
index=[]; counts={'train':0,'val':0,'test':0}; start=time.time()
for n,row in enumerate(manifest,1):
    case=row['id']; split=row['split']; counts[split]+=1
    source=args.train_dir if (args.train_dir/(case+'_ct.nii.gz')).exists() else ROOT/split
    cp=source/(case+'_ct.nii.gz'); mp=source/(case+'_seg.nii.gz')
    ct,spacing,_,_,_=header_and_data(cp); mask,_,_,_,_=header_and_data(mp)
    if ct.shape!=mask.shape: raise ValueError(f'CT/mask shape mismatch: {case}')
    h,endian,q,s=read_header(cp); codes=axis_codes(h,endian,q,s)
    ct=orient_ras(ct,codes); mask=orient_ras(mask,codes)
    # Standardize input intensity; preserve every axial slice, including all-background slices.
    lo,hi=WINDOW; ct=np.clip(ct.astype(np.float32),lo,hi); ct=(ct-lo)/(hi-lo)
    zcount=ct.shape[2]; images=np.empty((zcount,1,*TARGET),dtype=np.float16); labels=np.empty((zcount,1,*TARGET),dtype=np.uint8)
    for z in range(zcount):
        im=Image.fromarray(ct[:,:,z].T.astype(np.float32),mode='F').resize(TARGET,ct_interpolation)
        ma=Image.fromarray((mask[:,:,z].T>0).astype(np.uint8)*255).resize(TARGET,mask_interpolation)
        images[z,0]=np.asarray(im,dtype=np.float16)
        labels[z,0]=(np.asarray(ma)>0).astype(np.uint8)
    np.savez_compressed(OUT/(case+'.npz'),image=images,mask=labels,
                        case_id=np.array(case),split=np.array(split),slice_index=np.arange(zcount,dtype=np.int16),
                        spacing_mm=np.asarray(spacing,dtype=np.float32),source_shape=np.asarray(ct.shape,dtype=np.int16))
    index.append({'case_id':case,'split':split,'cache_file':f'{case}.npz','num_slices':zcount,
                  'spacing_x_mm':spacing[0],'spacing_y_mm':spacing[1],'spacing_z_mm':spacing[2],
                  'source_shape':'x'.join(map(str,ct.shape))})
    if n%20==0: print(f'Processed {n}/{len(manifest)} cases',flush=True)
with (OUT/'index.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=index[0].keys());w.writeheader();w.writerows(index)
config={'status':'project preprocessing v1; use the same settings for every experiment',
        'preprocess_config':str(args.config.resolve()),
        'split_manifest':str(args.manifest.resolve()),'split_counts':counts,'orientation':'canonical RAS using NIfTI qform/sform; all slices in axial plane',
        'ct':'clip HU to [-1000, 400], scale to [0,1], store float16','mask':'binary {0,1}, nearest-neighbor resize, store uint8',
        'resize_xy':'256x256 per axial slice; bilinear CT, nearest-neighbor mask','slices':'keep all slices including all-background slices',
        'spacing':'do not resample physical spacing; retain original spacing in index.csv/NPZ metadata',
        'augmentation':'none in cache; apply online to training split only; validation/test no augmentation',
        'cache':'one compressed NPZ per case; image/mask arrays shaped (Z,1,256,256)',
        'caveat':'If these settings change, regenerate one shared cache and use it for every experiment'}
(OUT/'preprocess_config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
print('DONE',len(index),'cases',counts,'slices',sum(x['num_slices'] for x in index),'seconds',round(time.time()-start,1), 'output',OUT.resolve())


