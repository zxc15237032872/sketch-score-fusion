"""Native Qwen binary defect baseline, with no SGIN or query bridges."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

KIND = 'qwen_native_defect_baseline_v1'
MODEL = '/app/model_cache/pretrained/Qwen2.5-VL-7B-Instruct'
ROOT = Path('/app/trained_models/description21')
REFERENCE = ROOT/'visual_epoch4_qwen_joint_resume_to_e10_f0_s42_20261222_004424_5eb14a/checkpoints/grounded_fold0_20261222_004446'


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def prompt(summary, row):
    """Only image-derived context and a label-independent question enter the LM."""
    return ('初步视觉候选证据（来自同一幅图像）：\n'+str(summary)+'\n\n'
            +'当前缺陷维度：'+str(row['dimension'])+'；Tag：'+str(row['tag'])+'。\n'
            +str(row['prompt'])+'\n仅回答 Yes 或 No。Yes 表示存在当前Tag缺陷，No 表示不存在。')


def token_ids(tokenizer):
    yes=tokenizer.encode('Yes',add_special_tokens=False)
    no=tokenizer.encode('No',add_special_tokens=False)
    if len(yes)!=1 or len(no)!=1 or yes==no:
        raise ValueError('Yes and No must be two distinct single-token verbalizers')
    return int(yes[0]),int(no[0])


def margin(logits, yes, no):
    if logits.ndim!=3 or logits.shape[1]<1 or yes==no:
        raise ValueError('Expected batched next-token logits and distinct verbalizers')
    return logits[:,-1,yes].float()-logits[:,-1,no].float()


def data(args):
    from train_two_pass_grounded import (load_image_score_targets,load_tag_rows,select_fold_image_keys,
                                         TwoPassImageDataset,calculate_tag_pos_weights,normalize_image_key)
    from pass1_grounding import load_grounding_records
    reference=json.loads((REFERENCE/'split_manifest.json').read_text())
    frame,targets=load_image_score_targets(args.all_csv)
    rows=load_tag_rows(args.per_defect_csv,targets)
    train,val=select_fold_image_keys(frame,rows.image_key,args.fold,args.seed,False,0)
    if args.fold!=0 or args.seed!=42 or (len(train),len(val))!=(1071,268) or train&val:
        raise ValueError('Baseline requires the complete Fold0/seed42 split')
    if train!=set(reference['train_images']) or val!=set(reference['val_images']):
        raise ValueError('Baseline image split differs from Full')
    for name,key in [('all_csv','all_csv_sha256'),('per_defect_csv','tag_csv_sha256'),('pass1_cache','pass1_cache_sha256')]:
        if sha(getattr(args,name))!=reference[key]:raise ValueError('Full resource changed: '+name)
    train_rows=rows[rows.image_key.isin(train)].copy();val_rows=rows[rows.image_key.isin(val)].copy()
    catalog=sorted(set(zip(train_rows.dimension,train_rows.tag)),key=lambda pair:pair[1])
    wanted=set(catalog)
    if len(catalog)!=25:raise ValueError('Expected 25 Tags')
    for _,group in rows.groupby('image_key'):
        if len(group)!=25 or set(zip(group.dimension,group.tag))!=wanted:raise ValueError('Incomplete image/Tag catalog')
    weights,statistics=calculate_tag_pos_weights(train_rows,1.,10.)
    records=load_grounding_records(args.pass1_cache,normalize_key=normalize_image_key,max_regions=1)
    if any(key not in records or not records[key].text.strip() for key in train|val):
        raise ValueError('Image-only summaries missing')
    split={'fold':0,'seed':42,'folds':5,'train_images':sorted(train),'val_images':sorted(val),
           **{key:reference[key] for key in ['all_csv_sha256','tag_csv_sha256','pass1_cache_sha256']},
           'reference_manifest':str(REFERENCE/'split_manifest.json'),'sgin_used':False}
    return (TwoPassImageDataset(train_rows,targets),TwoPassImageDataset(val_rows,targets),
            records,weights,statistics,split)


class Images:
    def __init__(self,directory):
        from train_two_pass_grounded import normalize_image_key
        from torchvision import transforms
        from sgin_teacher import build_training_transform
        files=[p for p in Path(directory).iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp'}]
        self.paths={normalize_image_key(p.name):p for p in files}
        if len(self.paths)!=len(files):raise ValueError('Duplicate image keys')
        steps=build_training_transform(horizontal_flip=True).transforms
        # Reuse all original PIL augmentation steps; Qwen supplies its own normalization.
        cutoff=next(i for i,operation in enumerate(steps) if isinstance(operation,transforms.ToTensor))
        self.transforms={True:transforms.Compose(steps[:cutoff]),False:transforms.Resize((224,224))}

    def read(self,key,training):
        from PIL import Image
        with Image.open(self.paths[key]) as source:
            return self.transforms[training](source.convert('L')).convert('RGB')


def inputs(processor,image,summary,rows,device):
    texts=[]
    for row in rows:
        message=[{'role':'user','content':[{'type':'image'},{'type':'text','text':prompt(summary,row)}]}]
        texts.append(processor.apply_chat_template(message,tokenize=False,add_generation_prompt=True))
    batch=processor(text=texts,images=[image]*len(rows),padding=True,return_tensors='pt')
    if batch['image_grid_thw'].shape!=(len(rows),3) or not bool(batch['attention_mask'][:,-1].all()):
        raise ValueError('Native image batching or left padding is invalid')
    return batch.to(device)


def vision_digest(model):
    import torch
    digest=hashlib.sha256();count=0
    for name,value in model.named_parameters():
        if 'visual' in name:
            if value.requires_grad:raise RuntimeError('Native vision encoder must remain frozen')
            digest.update(name.encode());digest.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            count+=value.numel()
    if not count:raise RuntimeError('Native visual encoder was not found')
    return {'sha256':digest.hexdigest(),'parameters':count}


def adapter_parameters(model):
    values=[(name,value) for name,value in model.named_parameters() if value.requires_grad]
    if not values or any('lora_' not in name or 'visual' in name for name,_ in values):
        raise RuntimeError('Only language LoRA parameters may train')
    return values


def metrics(logits,targets,names,images):
    from semantic_defect import classification_metrics
    result=classification_metrics(logits,targets,names,prefix='Val_Tag')
    result.update(Val_Images=float(images),Val_TagRows=float(len(targets)))
    return result


def validate_budget(args):
    if (args.epochs,args.fold,args.seed,args.gradient_accumulation_steps,args.tag_micro_batch_size)!=(5,0,42,16,4):
        raise ValueError('Authorized baseline is five full Fold0/seed42 epochs, image accumulation16 and Tag microbatch4')
    if args.lr!=8e-5 or args.weight_decay!=.01 or args.lora_rank!=64 or args.lora_dropout!=.05:
        raise ValueError('Keep the declared common LoRA optimization recipe')


def clean(value):
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,dict):return {key:clean(item) for key,item in value.items()}
    if isinstance(value,list):return [clean(item) for item in value]
    return value


def write(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)
