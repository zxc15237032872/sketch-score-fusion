"""Zero-shot validation followed by five LoRA epochs of native Qwen defect recognition."""
from __future__ import annotations
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import time
import uuid

from qwen_defect_baseline import (KIND,MODEL,data,Images,inputs,token_ids,margin,metrics,
                                  adapter_parameters,vision_digest,validate_budget,write,sha)


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-id',default=MODEL)
    p.add_argument('--all-csv',default='/workspace/data/csv_data/all.csv')
    p.add_argument('--per-defect-csv',default='/workspace/data/csv_data/005sketch_stage1_per_defect_train_002.csv')
    p.add_argument('--img-dir',default='/workspace/data/unpack_5be0a/alter_sketch1')
    p.add_argument('--pass1-cache',default='/workspace/cache/pass1_grounding.json')
    p.add_argument('--output-dir',required=True)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--fold',type=int,default=0);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--gradient-accumulation-steps',type=int,default=16)
    p.add_argument('--tag-micro-batch-size',type=int,default=4)
    p.add_argument('--lr',type=float,default=8e-5);p.add_argument('--weight-decay',type=float,default=.01)
    p.add_argument('--lora-rank',type=int,default=64);p.add_argument('--lora-dropout',type=float,default=.05)
    p.add_argument('--swanlab-project',default='two_pass_collaborative');p.add_argument('--swanlab-name')
    p.add_argument('--check-data-only',action='store_true')
    args=p.parse_args();args.no_swanlab=False;args.training_kind=KIND
    args.selection_policy='fixed_epoch5';args.classification_initial_epoch=0
    validate_budget(args)
    return args


def evaluate(model,processor,dataset,reader,summaries,yes,no,device,root,epoch):
    import torch
    from tqdm import tqdm
    values=[];targets=[];names=[];records=[]
    model.eval()
    with torch.no_grad():
        for index,sample in enumerate(tqdm(dataset,desc=f'Native Qwen validation epoch{epoch}'),1):
            image=reader.read(sample['image_key'],False);rows=sample['tag_rows'];zs=[]
            for start in range(0,25,4):
                batch=inputs(processor,image,summaries[sample['image_key']].text,rows[start:start+4],device)
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    output=model(**batch,use_cache=False,logits_to_keep=1)
                    z=margin(output.logits,yes,no)
                if not torch.isfinite(z).all():raise FloatingPointError('Nonfinite native Qwen logit margin')
                zs.extend(z.cpu().tolist())
            for row,z in zip(rows,zs,strict=True):
                y=float(row['has_defect']);prob=float(torch.tensor(z).sigmoid())
                values.append(z);targets.append(y);names.append(row['tag'])
                records.append({'image_key':sample['image_key'],'dimension':row['dimension'],'tag':row['tag'],
                                'has_defect':y,'probability':prob,'prediction':int(z>=0.),'logit':z})
            if index%25==0:
                write(root/'training_status.json',{'state':'running','phase':'zero_shot_validation' if epoch==0 else 'validation',
                                                   'epoch':epoch,'completed_images':index,'expected_images':268})
    if len(dataset)!=268 or len(records)!=6700:raise RuntimeError('Incomplete full-fold defect validation')
    result=metrics(values,targets,names,len(dataset));result['epoch']=epoch
    with (root/f'val_tag_predictions_epoch{epoch}.jsonl').open('w',encoding='utf-8') as stream:
        for row in records:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    return result


def train_epoch(model,processor,dataset,reader,summaries,weights,yes,no,device,
                optimizer,scheduler,generator,tracker,epoch,step,root):
    import torch
    from torch.nn import functional as F
    from tqdm import tqdm
    model.train()
    for name,module in model.named_modules():
        if name.endswith('visual'):module.eval()
    order=torch.randperm(len(dataset),generator=generator).tolist()
    progress=tqdm(total=len(order),desc=f'Native Qwen train epoch{epoch}')
    total_loss=0.;updates=0;start_time=time.monotonic()
    for group_start in range(0,len(order),16):
        group=order[group_start:group_start+16];optimizer.zero_grad(set_to_none=True);group_loss=0.
        for index in group:
            sample=dataset[index];image=reader.read(sample['image_key'],True);rows=sample['tag_rows'];image_loss=0.
            for start in range(0,25,4):
                chunk=rows[start:start+4]
                batch=inputs(processor,image,summaries[sample['image_key']].text,chunk,device)
                y=torch.tensor([r['has_defect'] for r in chunk],dtype=torch.float32,device=device)
                positive_weights=torch.tensor([weights[r['tag']] for r in chunk],dtype=torch.float32,device=device)
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    output=model(**batch,use_cache=False,logits_to_keep=1)
                    z=margin(output.logits,yes,no)
                    loss=F.binary_cross_entropy_with_logits(z,y,pos_weight=positive_weights)
                    scaled=loss*(len(chunk)/25)/len(group)
                if not torch.isfinite(scaled):raise FloatingPointError('Nonfinite native Qwen training objective')
                scaled.backward();image_loss+=float(loss.detach())*len(chunk)/25
            total_loss+=image_loss;group_loss+=image_loss/len(group)
            progress.update(1);progress.set_postfix(loss=f'{image_loss:.4f}',updates=updates)
        named=adapter_parameters(model)
        if any(value.grad is not None for name,value in model.named_parameters() if 'visual' in name):
            raise RuntimeError('Frozen native vision received parameter gradients')
        gradient_norm=torch.nn.utils.clip_grad_norm_([v for _,v in named],1.,error_if_nonfinite=True)
        if updates==0 and not float(gradient_norm)>0:raise RuntimeError('Language LoRA received no learning signal')
        optimizer.step();scheduler.step();updates+=1;step+=1
        tracker.log({'loss_tag_bce':group_loss,'lr':optimizer.param_groups[0]['lr'],
                     'gradient_norm':float(gradient_norm),'optimizer_step':step,
                     'vision_gradient_tensors':0},step,'train_step')
        write(root/'training_status.json',{'state':'running','phase':'training','epoch':epoch,
                                           'images_seen':min(group_start+len(group),len(order)),
                                           'expected_images':1071,'global_step':step})
    progress.close()
    if updates!=67:raise RuntimeError('Expected exactly 67 image-level optimizer updates')
    return {'Train_Tag_BCE':total_loss/len(dataset),'Train_Optimizer_Steps':updates,
            'Train_Images':len(dataset),'Train_Seconds':time.monotonic()-start_time},step


def link(root,name,target):
    temporary=root/(name+'.'+uuid.uuid4().hex+'.tmp')
    temporary.symlink_to(target.name,target_is_directory=True);os.replace(temporary,root/name)


def save(root,epoch,model,processor,optimizer,scheduler,generator,args,row,step,verbalizers):
    import torch
    from training_resume import capture_training_state
    path=root/f'epoch{epoch}';path.mkdir(exist_ok=False)
    model.save_pretrained(path,safe_serialization=True);processor.save_pretrained(path)
    torch.save({'epoch':epoch,'args':vars(args),'metrics':row,'model_id':args.model_id,
                'verbalizers':verbalizers,'score_source':None,'selection_policy':'fixed_epoch5'},path/'qwen_defect_state.pt')
    torch.save(capture_training_state(model,optimizer,scheduler,epoch,step,generator,total_steps=67,warmup_steps=0),path/'trainer_state.pt')
    link(root,'last',path)
    if epoch==5:link(root,'selected_epoch5',path)


def main():
    args=arguments()
    import torch
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
    from peft import LoraConfig,get_peft_model
    from train_two_pass_grounded import set_seed
    from swanlab_tracking import SwanLabTracker
    from semantic_defect import prior_probabilities,classification_metrics
    set_seed(args.seed)
    training,validation,summaries,weights,statistics,split=data(args)
    processor=AutoProcessor.from_pretrained(args.model_id,min_pixels=224*224,max_pixels=224*224)
    processor.tokenizer.padding_side='left';yes,no=token_ids(processor.tokenizer)
    if args.check_data_only:
        print('[NativeQwenDataCheck] '+json.dumps({'train_images':len(training),'val_images':len(validation),
              'val_tag_rows':len(validation)*25,'yes_token':yes,'no_token':no,'sgin_used':False}),flush=True)
        return
    if not torch.cuda.is_available():raise RuntimeError('Native Qwen baseline requires the existing GPU/PPU environment')
    root=Path(args.output_dir)/('qwen_defect_fold0_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S'))
    root.mkdir(parents=True,exist_ok=False)
    write(root/'run_config.json',vars(args));write(root/'split_manifest.json',split)
    write(root/'tag_pos_weights.json',statistics)
    references=['https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct',
                'https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/qwen2_5_vl',
                'https://huggingface.co/docs/peft/v0.16.0/en/package_reference/lora']
    protocol={'architecture':'Qwen2.5-VL native vision encoder + original LM head; no SGIN/query bridges',
              'source_references':references,'vision_pixels':[224,224],'input':'image, cached image-only summary, Tag question',
              'ground_truth_in_input':False,'reference_text_in_input':False,'scores_produced':False,
              'binary_logit':'logit(Yes)-logit(No)','yes_token':yes,'no_token':no,'threshold':.5,
              'initial_evaluation':'native frozen pretrained model before installing LoRA; epoch0 is not training',
              'selection':'fixed epoch5, no F1 epoch selection','shared_budget':'67 image-level updates per epoch; five epochs',
              'initialization_difference':'Qwen foundation model; no supervised SGIN expert or visual warmup',
              'processor_config_sha256':sha(Path(args.model_id)/'preprocessor_config.json')}
    write(root/'baseline_protocol.json',protocol)
    tracker=None
    try:
        tracker=SwanLabTracker(args,root);device=torch.device('cuda')
        model=Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_id,torch_dtype=torch.bfloat16).to(device)
        model.requires_grad_(False);reader=Images(args.img_dir)
        before=vision_digest(model);write(root/'vision_freeze_audit.json',{'before':before,'epochs':[]})
        initial=evaluate(model,processor,validation,reader,summaries,yes,no,device,root,0)
        priors=prior_probabilities(statistics)
        names=[r['tag'] for s in validation for r in s['tag_rows']]
        truth=[r['has_defect'] for s in validation for r in s['tag_rows']]
        prior_z=[math.log(priors[name]/(1-priors[name])) for name in names]
        initial.update(classification_metrics(prior_z,truth,names,prefix='Val_TrainPrior_Tag'))
        write(root/'initial_metrics.json',initial);history=[initial];write(root/'epoch_metrics.json',history)
        tracker.log({k:v for k,v in initial.items() if k!='epoch'},0,'zero_shot')
        print('[NativeQwenZeroShot] '+json.dumps({k:initial[k] for k in ['Val_Tag_F1','Val_Tag_Macro_F1','Val_Tag_Macro_AP']}),flush=True)
        set_seed(args.seed)
        model=get_peft_model(model,LoraConfig(r=args.lora_rank,lora_alpha=2*args.lora_rank,
            target_modules=['q_proj','k_proj','v_proj','o_proj'],lora_dropout=args.lora_dropout,bias='none',task_type='CAUSAL_LM'))
        for name,value in model.named_parameters():
            if 'visual' in name:value.requires_grad=False
        model.config.use_cache=False;model.gradient_checkpointing_enable();model.enable_input_require_grads()
        named=adapter_parameters(model)
        write(root/'trainable_parameters.json',{'names':[name for name,_ in named],
              'parameters':sum(p.numel() for _,p in named),'native_vision_frozen':True})
        optimizer=torch.optim.AdamW([p for _,p in named],lr=args.lr,weight_decay=args.weight_decay)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:1.)
        generator=torch.Generator().manual_seed(args.seed);step=0;audit=[]
        for epoch in range(1,6):
            train_metrics,step=train_epoch(model,processor,training,reader,summaries,weights,yes,no,device,
                                           optimizer,scheduler,generator,tracker,epoch,step,root)
            result=evaluate(model,processor,validation,reader,summaries,yes,no,device,root,epoch)
            row={**result,**train_metrics};history.append(row)
            save(root,epoch,model,processor,optimizer,scheduler,generator,args,row,step,{'Yes':yes,'No':no})
            audit.append({'epoch':epoch,'vision_gradient_tensors':0,'only_language_lora_trainable':True,'global_step':step})
            write(root/'epoch_metrics.json',history);write(root/f'epoch{epoch}_metrics.json',row)
            write(root/'vision_freeze_audit.json',{'before':before,'epochs':audit})
            tracker.log({k:v for k,v in row.items() if k!='epoch'},epoch,'val')
            print(f"[NativeQwenEpoch {epoch}] TagF1={row['Val_Tag_F1']:.6f}; MacroAP={row['Val_Tag_Macro_AP']:.6f}; updates={step}",flush=True)
        # PEFT prefixes parameter names; strip only the wrapper prefix for state identity.
        visual=model.get_base_model()
        after=vision_digest(visual)
        if before!=after:raise RuntimeError('Native frozen vision encoder changed')
        write(root/'vision_freeze_audit.json',{'before':before,'after':after,'unchanged':True,'epochs':audit})
        write(root/'fixed_selection.json',{'epoch':5,'policy':'fixed_epoch5','metric_selection':False,
                                          'checkpoint':str(root/'epoch5')})
        tracker.finish()
        write(root/'training_status.json',{'state':'completed','phase':'finished','epochs_trained':5,
                                           'zero_shot_evaluations':1,'global_step':step})
        print('[Done] native Qwen zero-shot + LoRA epochs1-5; fixed epoch5; '+str(root),flush=True)
    except BaseException as error:
        write(root/'training_status.json',{'state':'failed','error':str(error)})
        if tracker is not None:
            tracker.state.update(state='failed');tracker._save_status()
        raise


if __name__=='__main__':main()
