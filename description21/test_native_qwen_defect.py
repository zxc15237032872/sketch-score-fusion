"""Real native vision/LM forward and LoRA gradients on a tiny Qwen config, on server CPU."""
import copy
from pathlib import Path
import unittest


@unittest.skipUnless(Path('/app/model_cache/pretrained/Qwen2.5-VL-7B-Instruct/config.json').is_file(),
                     'Requires the authorized server tokenizer, no external model download')
class NativeQwenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import AutoConfig,AutoProcessor
        from qwen_defect_baseline import MODEL
        torch.set_num_threads(1)
        cls.processor=AutoProcessor.from_pretrained(MODEL,min_pixels=224*224,max_pixels=224*224)
        cls.processor.tokenizer.padding_side='left'
        cls.config=AutoConfig.from_pretrained(MODEL)
        text_config=getattr(cls.config,'text_config',cls.config)
        for name,value in dict(hidden_size=32,intermediate_size=64,num_hidden_layers=1,
                               num_attention_heads=4,num_key_value_heads=2).items():
            setattr(text_config,name,value);setattr(cls.config,name,value)
        if hasattr(text_config,'head_dim'):text_config.head_dim=8
        scaling=copy.deepcopy(text_config.rope_scaling)
        scaling['mrope_section']=[1,1,2]
        text_config.rope_scaling=scaling;cls.config.rope_scaling=copy.deepcopy(scaling)
        cls.config._attn_implementation='eager'
        text_config._attn_implementation='eager'
        for name,value in dict(depth=1,hidden_size=32,intermediate_size=64,num_heads=4,
                               out_hidden_size=32,fullatt_block_indexes=[0]).items():setattr(cls.config.vision_config,name,value)
        cls.config.vision_config._attn_implementation='eager'

    def setUp(self):
        import torch
        from PIL import Image
        from transformers import Qwen2_5_VLForConditionalGeneration
        from qwen_defect_baseline import token_ids
        torch.manual_seed(42)
        text_config=getattr(self.config,'text_config',self.config)
        self.assertEqual((text_config.hidden_size,text_config.num_hidden_layers),(32,1))
        self.model=Qwen2_5_VLForConditionalGeneration(copy.deepcopy(self.config)).float().eval()
        self.assertLess(sum(p.numel() for p in self.model.parameters()),12_000_000)
        self.model.requires_grad_(False)
        self.image=Image.new('RGB',(224,224),(150,150,150))
        self.rows=[{'dimension':'构图','tag':'动态僵硬','prompt':'是否存在动态僵硬？'},
                   {'dimension':'结构','tag':'眼睛结构把控不准','prompt':'是否存在眼睛结构把控不准？'}]
        self.yes,self.no=token_ids(self.processor.tokenizer)

    def batch(self,rows=None):
        from qwen_defect_baseline import inputs
        return inputs(self.processor,self.image,'人物素描。',rows or self.rows,'cpu')

    def test_forward_really_uses_native_vision_and_last_token_logits(self):
        import torch
        from qwen_defect_baseline import margin
        visual=next(module for name,module in self.model.named_modules() if name.endswith('visual'))
        calls=[];hook=visual.register_forward_hook(lambda *unused:calls.append(1))
        with torch.no_grad():out=self.model(**self.batch(),use_cache=False,logits_to_keep=1)
        hook.remove()
        self.assertEqual(len(calls),1)
        self.assertEqual(tuple(out.logits.shape[:2]),(2,1))
        self.assertTrue(torch.isfinite(margin(out.logits,self.yes,self.no)).all())

    def test_left_padded_batch_matches_individual_native_image_queries(self):
        import torch
        from qwen_defect_baseline import margin
        with torch.no_grad():
            batched=margin(self.model(**self.batch(),use_cache=False,logits_to_keep=1).logits,self.yes,self.no)
            individual=torch.cat([margin(self.model(**self.batch([row]),use_cache=False,logits_to_keep=1).logits,
                                          self.yes,self.no) for row in self.rows])
        torch.testing.assert_close(batched,individual,rtol=1e-4,atol=1e-4)

    def test_lora_initial_function_and_gradient_preserve_native_vision(self):
        import torch
        from peft import LoraConfig,get_peft_model
        from qwen_defect_baseline import margin,vision_digest,adapter_parameters
        with torch.no_grad():base=margin(self.model(**self.batch(),use_cache=False,logits_to_keep=1).logits,self.yes,self.no)
        before=vision_digest(self.model)
        model=get_peft_model(self.model,LoraConfig(r=4,lora_alpha=8,target_modules=['q_proj','k_proj','v_proj','o_proj'],
                                                  lora_dropout=0.,bias='none',task_type='CAUSAL_LM'))
        model.eval()
        with torch.no_grad():adapted=margin(model(**self.batch(),use_cache=False,logits_to_keep=1).logits,self.yes,self.no)
        torch.testing.assert_close(base,adapted,rtol=0,atol=1e-6)
        model.train();model.gradient_checkpointing_enable();model.enable_input_require_grads()
        z=margin(model(**self.batch(),use_cache=False,logits_to_keep=1).logits,self.yes,self.no)
        torch.nn.functional.binary_cross_entropy_with_logits(z,torch.tensor([1.,0.])).backward()
        named=adapter_parameters(model)
        self.assertGreater(sum(float(p.grad.abs().sum()) for _,p in named if p.grad is not None),0.)
        self.assertTrue(all(p.grad is None for name,p in model.named_parameters() if 'visual' in name))
        optimizer=torch.optim.AdamW([p for _,p in named],lr=8e-5,weight_decay=.01);optimizer.step()
        self.assertEqual(before,vision_digest(model.get_base_model()))


if __name__=='__main__':unittest.main()
