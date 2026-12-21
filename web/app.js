/* Client-side configuration builder. No network requests or external dependencies. */
'use strict';
const S=window.CONFIG_SCHEMA, P=S.properties;
const $=id=>document.getElementById(id);
const clone=v=>JSON.parse(JSON.stringify(v));
const has=(o,k)=>Object.prototype.hasOwnProperty.call(o,k);
const badKeys=new Set(['__proto__','prototype','constructor']);
const node=(tag,cls,txt)=>{const n=document.createElement(tag);if(cls)n.className=cls;if(txt!==undefined)n.textContent=txt;return n;};
const get=(o,path)=>path.reduce((a,k)=>a?.[k],o);
function set(o,path,value){for(const k of path)if(badKeys.has(k))throw Error('Unsafe key');const key=path.at(-1);for(const k of path.slice(0,-1)){if(!o[k]||typeof o[k]!=='object'||Array.isArray(o[k]))o[k]={};o=o[k];}if(value===undefined)delete o[key];else o[key]=value;}
function defaults(s){if(has(s,'default'))return clone(s.default);if(s.properties){const o={};for(const [k,v] of Object.entries(s.properties)){const d=defaults(v);if(d!==undefined)o[k]=d;}return o;}return undefined;}
function merge(a,b){const result=clone(a);for(const [k,v] of Object.entries(b||{})){if(badKeys.has(k))throw Error('Unsafe JSON key');result[k]=v&&typeof v==='object'&&!Array.isArray(v)&&result[k]&&typeof result[k]==='object'&&!Array.isArray(result[k])?merge(result[k],v):clone(v);}return result;}
const archNames={egnn_v04:'EIE-EGNN v0.4 · static',egnn_v04_flex:'EIE-EGNN v0.4 · flex',dpmm:'DPMM · static',egnn:'EIE-EGNN v0.3 · legacy static',dpmm_flex:'DPMM · flex',egnn_flex:'EIE-EGNN v0.3 · legacy flex'};
// UI identifiers keep old import keys. Public YAML uses the EIE names.
const published={egnn:'eie-egnn',egnn_flex:'eie-egnn-flex',egnn_v04:'eie-egnn-v04',egnn_v04_flex:'eie-egnn-v04-flex',dpmm:'dpmm',dpmm_flex:'dpmm-flex'};
const internal=id=>Object.keys(published).find(k=>published[k]===id)||id;
const transferKeys=['source_format','preserve_split','finetuner','rank','alpha','refit_reference','cleanup_only'];
let workflow='fresh',bundle=null;
function outputConfig(c){
 const out=clone(c);
 if(workflow==='resume'&&bundle){
   const previous=clone(bundle.config);
   previous.trainer={...previous.trainer,resume_from:c.trainer.resume_from,pretrained_from:null,overwrite:false,epochs:c.trainer.epochs,device:c.trainer.device,out_dir:c.trainer.out_dir};
   delete previous.trainer.save_path;delete previous.trainer.progress_txt;
   return previous;
 }
 if(bundle&&['transfer','script'].includes(workflow)){
    out.model=clone(bundle.config.model);
    if(workflow==='script'){
      out.input=bundle.config.input;
      out.adapter_kwargs=clone(bundle.config.adapter_kwargs);
      for(const key of ['datasets','split','storage','energy_normalization','sampling','outlier_detection']){
        if(bundle.config[key])out[key]=clone(bundle.config[key]);else delete out[key];
      }
    }
 }
 out.model.architecture=published[c.model.architecture];
 return out;
}
function choose(parent,id,title,options,value,change){
 const box=node('div','field'),lab=node('label','',title),select=node('select');
 select.id=id;lab.htmlFor=id;
 for(const [k,v] of Object.entries(options)){const option=node('option','',v);option.value=k;select.append(option);}
 select.value=value; select.onchange=()=>{change(select.value);render();};
 box.append(lab,select);parent.append(box);
}
function action(parent,title,func){
 const b=node('button','secondary',title);b.type='button';b.onclick=()=>{func();render();};parent.append(b);return b;
}
function transferPreset(){
 const t=state.trainer;
 Object.assign(state.optim,{algorithm:'adamw',weight_decay:0.0001,lr:({full:0.00003,head:0.0001,lora:0.0001,qlora:0.00005})[t.finetuner],schedule:'plateau',plateau:{factor:.5,patience:8,min_lr:1e-6}});
 Object.assign(state.weight_schedule,{w_ene:1,w_grad_max:1});
 Object.assign(t,{grad_clip:5,gradient_norm_interval:t.mode?.endsWith('v4')?50:0,early_stop_patience:30,print_detail:'full'});
 if(t.finetuner.endsWith('lora'))Object.assign(t,{rank:8,alpha:16});
}
function setTask(mode){
 workflow=mode;
 if(bundle){
   const input=clone(bundle.config);
   input.model.architecture=internal(input.model.architecture);
   state=merge(legacyInitial(),input);state.losses=input.losses;
   state.trainer=merge(state.trainer,bundle.resolved.trainer);
   state.trainer.resume_from=state.trainer.pretrained_from=null;
   if(!input.input&&input.datasets)state.input=input.datasets.flatMap(d=>d.input);
   if(numpy())migrateUnits(state.adapter_kwargs);
   state.trainer.species=bundle.resolved.trainer.species;
   state.trainer.mode=bundle.resolved.trainer.mode||(flex()?'trainer-flex':'trainer-static');
   state.trainer.out_dir=bundle.resolved.trainer.out_dir+'_'+mode;
   delete state.trainer.save_path;delete state.trainer.progress_txt;
 }
 const t=state.trainer;
 for(const k of transferKeys) delete t[k];
 t.overwrite=false;t.resume_from=null;t.pretrained_from=null;
 if(mode==='resume'){
    t.resume_from=bundle?.resolved.trainer.save_last===false?bundle.best_path:bundle?.last_path||'runs/source/last.pt';
    if(bundle)t.epochs=bundle.resolved.trainer.epochs+(['onecycle','warmup_cosine'].includes(bundle.resolved.optim.schedule)?0:50);
 }else if(mode!=='fresh'){
    t.source_format=mode==='script'?'script':'checkpoint';
    t.pretrained_from=mode==='script'?(bundle?.script_dir||bundle?.resolved.trainer.out_dir||'runs/source')+'/model_script.pt':bundle?.best_path||'runs/source/ckpt.pt';
    t.preserve_split=mode!=='transfer'; t.refit_reference=mode==='transfer';
    t.finetuner='full';
    if(mode==='transfer')transferPreset();
 }
}
function renderWorkflow(){
 const box=$('task');box.replaceChildren();
 const grid=node('div','fields');
 choose(grid,'workflow','Run type',{fresh:'Fresh training',resume:'Resume optimizer and weights',script:'Restart weights · same data',transfer:'Fine-tune · new data'},workflow,setTask);
 const lab=node('label','field','Restore run.json from a previous run'),file=node('input');file.type='file';file.accept='.json';file.id='run-file';
 file.onchange=async()=>{
  try{
   const obj=JSON.parse(await file.files[0].text());assertSafe(obj);
   if(obj.format!=='mlp-qmmm-transfer-1'||!obj.config?.model||!obj.resolved?.trainer||!obj.split_indices||!archNames[internal(obj.config.model.architecture)])throw Error('Choose the run.json generated by training.');
   bundle=obj;setTask(workflow==='fresh'?'resume':workflow);render();
  }catch(err){$('messages').prepend(node('div','error',err.message));}
 };
 lab.append(file);grid.append(lab);box.append(grid);
 const t=state.trainer;
 if(bundle)box.append(node('p','', 'Source · '+bundle.resolved.trainer.out_dir+'  /  seed '+bundle.resolved.trainer.seed+'  /  '+Object.entries(bundle.split_indices).map(([k,v])=>k+' '+v.length).join(' · ')));
 box.append(node('p','',({fresh:'Choose a trainer and start from new weights.',resume:'Use last.pt and retain the best checkpoint beside it. Set total epochs and a new output folder. Fixed-length schedules retain their original horizon.',script:'Reuse the exact split and normalization. Optimizer and schedule start over. Keep run.json beside the script.',transfer:'Choose a new dataset and output folder. Keep the model layout and species order. Review whether to refit energy references.'})[workflow]));
 if(workflow==='transfer'||workflow==='script'){
   const row=node('div','fields');box.append(row);
   choose(row,'source-format','Weights from',{checkpoint:'Checkpoint',script:'TorchScript + run.json'},t.source_format,v=>{
    t.source_format=v;t.pretrained_from=v==='checkpoint'?bundle?.best_path||'runs/source/ckpt.pt':(bundle?.script_dir||bundle?.resolved.trainer.out_dir||'runs/source')+'/model_script.pt';
   });
   if(workflow==='transfer'){
    choose(row,'tuner','Fine-tuning method',{full:'Full network',head:'Fitting heads only',lora:'LoRA',qlora:'QLoRA · NF4 experimental'},t.finetuner,v=>{t.finetuner=v;delete t.rank;delete t.alpha;transferPreset();});
    if(t.finetuner.endsWith('lora')){for(const k of ['rank','alpha'])row.append(makeField(['trainer',k],P.trainer.properties[k]));}
    row.append(makeField(['trainer','refit_reference'],P.trainer.properties.refit_reference,{title:'Refit energy reference on target training data'}));
    action(box,'Apply recommended fine-tuning settings',transferPreset).className='primary';
    box.append(node('p','', 'Check LR, fixed loss weights, clipping, training split and reference energy. NF4 changes the starting potential. Validate forces before deployment.'));
   }
 }
}
function dataRows(root){
 if(!flex()||!numpy())return;
 const keys=['datasets','energy_normalization','outlier_detection','split','sampling','storage'];
 const card=node('div','field wide');root.append(card);
 if(!state.datasets){
   action(card,'+ Use multiple systems',()=>{
    Object.assign(state,{datasets:[{name:'system_A',input:state.input},{name:'system_B',input:'./data/B/*.npz'}],energy_normalization:{method:'atomic_reference',scale:'none'},split:{strategy:'stratified_system'},sampling:{strategy:'uniform_systems'},storage:{backend:'sharded'},outlier_detection:{enabled:false,group_by:'system_id',energy:true,energy_fence_k:3.5,gradient:{enabled:false,fence_k:3.5,metric:'max_l2'}}});
    Object.assign(state.adapter_kwargs,{energy_outlier:false,de_outlier:false,grad_outlier:false});
   });return;
 }
 card.append(node('strong','','Use consistent energy, coordinate and gradient units and sign across all systems. Each directory should contain one NPZ per frame.'));
 state.datasets.forEach((source,i)=>{
  const grid=node('div','fields');card.append(grid);
  for(const key of ['name','input']){
   const lab=node('label','field',key==='name'?'System '+(i+1):'Directory or glob'),input=node('input');
   input.value=Array.isArray(source[key])?source[key].join(' | '):source[key];input.id='system-'+i+'-'+key;
   input.oninput=()=>{const v=input.value.trim();source[key]=key==='input'&&v.includes('|')?v.split('|').map(x=>x.trim()):v;update();};
   lab.append(input);grid.append(lab);
  }
  action(grid,'Remove',()=>{state.datasets.splice(i,1);if(!state.datasets.length)for(const k of keys)delete state[k];});
 });
 action(card,'+ Add system',()=>state.datasets.push({name:'system_'+(state.datasets.length+1),input:''}));
 action(card,'Use single dataset',()=>{for(const k of keys)delete state[k];});
 const o=state.outlier_detection??={enabled:false};
 o.gradient??={enabled:false,metric:'max_l2',fence_k:3.5};
 section(card,'Per-system outlier checks · fit on training data',['outlier_detection'],Object.fromEntries(['enabled','energy','energy_fence_k','delta','gradient'].map(k=>[k,P.outlier_detection.properties[k]])),true);
 card.append(node('small','','ΔE filtering requires high and low energies. Start with 3.5 IQR and review filter_report.json. Multisystem energy references override the single-system mean.'));
 state.energy_normalization??={method:'atomic_reference',scale:'none'};
 card.append(makeField(['energy_normalization','method'],P.energy_normalization.properties.method,{title:'Energy reference'}));
}

const modeNames={diff:'Δ energy',diff_demean:'Δ energy · demeaned',diff_divmean:'Δ energy · divide by mean',diff_zscore:'Δ energy · z-score',high:'High-level energy',high_demean:'High-level · demeaned',low:'Low-level energy',low_demean:'Low-level · demeaned'};
const lossNames={energy:'Energy',qm_grad:'QM Cartesian gradients',mm_grad:'MM Cartesian gradients',mm_espgrad:'MM ESP gradients',mm_esp:'MM-site ESP (∂E/∂q)'};
const displayNames={mode:'Mode',mm_radius:'Near-field radius (Å)',mm_power:'Distance exponent',mm_floor:'Far-field weight floor',mm_top_k:'MM top k',qm_top_k:'QM top k',Cs:'Scalar channels (Cs)',Cv:'Vector channels (Cv)',Cs_phi:'ESP scalar channels (Cs_phi)',rc:'Cutoff radius (Å)',n_rbf:'Radial basis size',kmax:'Maximum neighbors (0 = unlimited)',neuron:'Layer widths',n_types:'Species-channel capacity',energy_stats_scope:'Energy statistics scope',mm_equal_frame_weight:'MM frame-equal weighting',qm_equal_frame_weight:'QM frame-equal weighting',max_qm:'QM padding capacity',max_mm:'MM padding capacity',energy_mode:'Energy learning mode',input_units:'Legacy input units',energy_unit:'Raw energy unit',gradient_unit:'Raw gradient / force unit',coordinate_unit:'Raw coordinate unit',input_gradient_type:'Input gradient convention',max_qq_pairs_per_batch:'QM–QM candidate pair budget',max_qmmm_pairs_per_batch:'QM–MM candidate pair budget',max_qm_atoms_per_batch:'QM atom budget',species:'Species vocabulary (atomic numbers)',rot_aug:'Rotation augmentation',mm_charge_zero_eps:'Zero-charge masking threshold',use_phi:'Use electrostatic potential',use_E:'Use electric field',inject_E_into_v:'Inject field into vector features',add_E_norm_to_s:'Add field norm to scalar features',local_mm:'Local MM embedding',field_gradient:'Electric-field gradient tensor',amp:'Precision / AMP',goal_stop:'Goal-based stopping'};
const label=k=>displayNames[k]||k.replaceAll('_',' ').replace(/^./,s=>s.toUpperCase());
const flex=()=>state.model.architecture.endsWith('_flex');
const egnn=()=>state.model.architecture.startsWith('egnn');
const legacyUnits={ev:['ev','ev/angstrom','angstrom'],kcalmol:['kcal/mol','kcal/mol/angstrom','angstrom'],hartreeA:['hartree','hartree/angstrom','angstrom'],hartreeB:['hartree','hartree/bohr','bohr']};
const unitKeys=['energy_unit','gradient_unit','coordinate_unit'];
function migrateUnits(a){const u=legacyUnits[a.input_units??'ev'];if(!u)throw Error('Unknown legacy input_units: '+a.input_units);unitKeys.forEach((k,i)=>{if(!has(a,k))a[k]=u[i]});delete a.input_units;return a;}
const numpy=()=>state.adapter==='numpy_folder'||state.adapter==='numpy';
const modelBranch=arch=>P.model.allOf.find(x=>x.if.properties.architecture.enum.includes(arch)).then.properties;
function modelDefaults(arch,efficient=false){let o={architecture:arch,...defaults({properties:{...P.model.properties,...modelBranch(arch)}})};if(efficient&&arch.startsWith('egnn')){o=merge(o,window.EFFICIENT_MODEL);delete o.n_types;}delete o.module;delete o.class;delete o.inputs;o.architecture=arch;return o;}
function legacyInitial(){return {adapter:'numpy_folder',input:'./dataset/*.npz',adapter_kwargs:migrateUnits({...defaults(P.adapter_kwargs),energy_mode:'diff_demean',energy_outlier:false,flex:true,max_qm:null,max_mm:null}),model:modelDefaults('egnn_flex',true),trainer:{...defaults(P.trainer),device:'cuda',out_dir:'runs/egnn_flex',export_script:false,rot_aug:false,max_qm_atoms_per_batch:3000,max_qq_pairs_per_batch:100000,max_qmmm_pairs_per_batch:5000000,print_units:'kcal/mol'},optim:defaults(P.optim),weighting:{uncertainty:false},weight_schedule:{...defaults(P.weight_schedule),w_ene:1,w_grad_max:1},masks:{},losses:{energy:{type:'mse',weight:1},qm_grad:{type:'mse',weight:1},mm_grad:{type:'mse',weight:1}}};}
// Presets are for new runs. Keep the user's target surface, paths, units and species.
function repulsionAllowed(c){const n=c.energy_normalization||{},mode=c.adapter_kwargs.energy_mode||'';return !mode.startsWith('diff')&&!['zscore','divmean'].some(x=>mode.endsWith(x))&&(n.scale??'none')==='none'&&n.method!=='atomic_reference_zscore';}
function recommendedModel(c){const arch=c.model.architecture,key=arch.startsWith('egnn_v04')?'egnn_v04':arch.startsWith('egnn')?'egnn':'dpmm';const m=merge(modelDefaults(arch,false),window.RECOMMENDED_PRESETS[key].model);m.architecture=arch;delete m.n_types;if(key.startsWith('egnn'))m.md_stability.pair_readout=m.md_stability.repulsion=repulsionAllowed(c);return m;}
const spatialKeys=["mm_distance_weighting", "mm_radius", "mm_power", "mm_floor", "mm_top_k", "mm_tail_fraction", "spatial_metrics", "gradient_norm_interval", "adaptive_balance"];
function setTrainer(c,v4){
 const packed=c.model.architecture.endsWith('_flex');
 c.trainer.mode='trainer-'+(packed?'flex':'static')+(v4?'v4':'');
 const options=window.RECOMMENDED_PRESETS.egnn_v04.trainer;
 for(const k of spatialKeys){if(v4)c.trainer[k]=options[k];else delete c.trainer[k];}
 c.trainer.qm_tail_fraction=v4 ? 0.2 : 0;
 c.trainer.qm_equal_frame_weight=v4;
}
function applyRecommended(c){const arch=c.model.architecture,key=arch.startsWith('egnn_v04')?'egnn_v04':arch.startsWith('egnn')?'egnn':'dpmm',packed=arch.endsWith('_flex'),p=window.RECOMMENDED_PRESETS[key];c.model=recommendedModel(c);setTrainer(c,true);
 Object.assign(c.trainer,{qm_tail_fraction:p.trainer.qm_tail_fraction??0,qm_top_k:4,qm_equal_frame_weight:p.trainer.qm_equal_frame_weight??false});
 // Keep data identity, units, device, species, existing padding and output path.
 for(const k of ['energy_outlier','de_outlier','grad_outlier'])c.adapter_kwargs[k]=false;
 if((c.adapter_kwargs.energy_mode||'').startsWith('diff'))c.adapter_kwargs.compute_deltas=true;
 Object.assign(c.trainer,{batch_size:packed?8:1,amp:'off',grad_clip:p.trainer.grad_clip,energy_stats_scope:'train',rot_aug:false,center:true,export_script:!packed,early_stop_patience:p.trainer.early_stop_patience,monitor:'val_unw'});c.trainer.goal_stop=defaults(P.trainer.properties.goal_stop);
 if(packed)Object.assign(c.trainer,{max_qm_atoms_per_batch:3000,max_qq_pairs_per_batch:100000,max_qmmm_pairs_per_batch:5000000});
 c.optim=merge(defaults(P.optim),p.optim);c.weighting=merge(defaults(P.weighting),p.weighting);c.weight_schedule=merge(defaults(P.weight_schedule),p.weight_schedule);
 // Replace core supervision aliases; preserve optional ESP only when explicitly enabled and supported.
 const esp=c.losses?.mm_esp;c.losses=clone(p.losses);if(esp&&(c.adapter==='numpy_folder'||c.adapter==='numpy'))c.losses.mm_esp=esp;
 return c;}
function initial(){const c=legacyInitial();c.model=modelDefaults('egnn_v04',false);c.adapter_kwargs.energy_mode='high_demean';c.adapter_kwargs.flex=false;c.adapter_kwargs.max_mm=null;c.trainer.out_dir='runs/eie-egnn-v04';return applyRecommended(c);}
function presetInfo(){const p=$('preset-info'),md=state.model.md_stability,locked=Boolean(state.trainer.resume_from||state.trainer.pretrained_from);$('recommended').textContent='Apply recommended settings for '+archNames[state.model.architecture];$('recommended').disabled=locked;$('defaults').disabled=locked;$('efficient').disabled=locked;const arch=$('model.architecture');if(arch)arch.disabled=locked;p.replaceChildren();const title=node('strong','',egnn()?'EIE-EGNN · starting point':'DPMM · conservative training starting point');p.append(title,node('p','',egnn()?'64 scalar / 16 vector channels, 3 layers, smooth 6 Å messages, 4.5 Å local MM features; optional v0.4 physical priors.':'Descriptor [25, 50, 100], ESP [5, 10, 20], fitting [240, 240, 240]. No EGNN-only physical priors.'));
 if(md?.pair_readout)p.append(node('p','','EGNN v0.4 · learned pair energy. '+(md.contact_pairs?'Contact settings apply to all matching QM pairs, including phosphate O. Check reference scans and species order.':'No system-specific contacts selected.')));
 if(state.model.architecture.startsWith('egnn_v04'))p.append(node('p','','Separate intrinsic and embedding energies. Leave species blank for automatic detection from QM atomic numbers, including N. Choose the trainer and loss settings below.'));
 const preset=window.RECOMMENDED_PRESETS[state.model.architecture.startsWith('egnn_v04')?'egnn_v04':egnn()?'egnn':'dpmm'];
 p.append(node('p','','Recommended starting values · learning rate '+preset.optim.lr+' · batch '+(flex()?8:1)+' · energy / QM gradient / MM gradient weights '+['energy','qm_grad','mm_grad'].map(k=>preset.losses[k].weight).join(' / ')+(egnn()?' · quintic cutoffs · no stretch restraints':'')));
 p.append(node('p','',egnn()?(md?.enabled?'MD conditioning enabled; nuclear repulsion '+(md.repulsion?'on for full, unscaled energy.':'off. Required for delta/scaled targets; reapply the preset to restore for full unscaled targets.'):'MD conditioning disabled in current model. Apply the recommended preset for a new MD-oriented run.'):'DPMM uses the existing v0.4 architecture. Validate the potential, force units and MD behaviour separately.'));
 p.append(node('p','',(flex()?'Packed batch budget and eager API; not the five-input physical-unit export.':'Static layout. Leave NumPy max_mm blank for batch-local padding.')+' Recommended button replaces architecture, selected training settings, optimizer and core loss weights; disables legacy outlier filters. Keeps target, input paths, units, species and padding. '+(locked?'Clear checkpoint paths before applying a new-run preset.':'Retune weights and batch size on your dataset.')));}
let state=initial(), invalid=new Map(), currentYAML='', currentErrors=[];
function errorsAt(path,msg){const id=path.join('.');if(msg)invalid.set(id,msg);else invalid.delete(id);}
function parseList(str,item){const parts=str.trim()?str.split(/[\s,]+/).filter(Boolean):[];return parts.map(p=>{if(item?.type==='integer'||item?.type==='number'){const n=Number(p);if(!Number.isFinite(n)||(item.type==='integer'&&!Number.isInteger(n)))throw Error('Use valid '+item.type+' values separated by commas.');return n;}return p;});}
function assertSafe(value){if(value&&typeof value==='object')for(const [k,v] of Object.entries(value)){if(badKeys.has(k))throw Error('Unsafe JSON key: '+k);assertSafe(v);}}
function makeField(path,s,opts={}){
 const k=path.at(-1), id=path.join('.'), v=get(state,path), types=Array.isArray(s.type)?s.type:[s.type], type=types.find(t=>t!=='null');
 const f=node('div','field'+(type==='object'||opts.wide?' wide':''));const lab=node('label','',opts.title||label(k));lab.htmlFor=id;let el;
 if(s.const===false){return f;}
 if(s.enum){el=node('select');for(const item of s.enum){let op=node('option','',opts.names?.[item]||String(item));op.value=String(item);el.append(op);}el.value=String(v??s.default??s.enum[0]);}
 else if(type==='boolean'){el=node('input');el.type='checkbox';el.checked=Boolean(v??s.default);lab.className='checkbox-label';lab.prepend(el);f.append(lab);}
 else if(type==='object'){el=node('textarea');el.value=JSON.stringify(v??{},null,2);el.spellcheck=false;}
 else {el=node('input');el.type=type==='integer'||type==='number'?'number':'text';if(el.type==='number'){el.step=type==='integer'?'1':'any';if(s.minimum!==undefined)el.min=s.minimum;}if(type==='array')el.value=Array.isArray(v)?v.join(', '):'';else el.value=v??'';el.placeholder=types.includes('null')?'Auto / null':v===undefined?'Use backend default':'';}
 el.id=id;el.dataset.path=id;if(type!=='boolean')f.append(lab,el);
 const detail=opts.help||s.description||(types.includes('null')?'Blank = auto / null.':type==='array'?'Comma-separated values.':'');if(detail)f.append(node('small','',detail));
 const event=el.tagName==='SELECT'||el.type==='checkbox'?'change':'input';el.addEventListener(event,()=>{try{let val;if(el.type==='checkbox')val=el.checked;else if(s.enum)val=el.value;else if(type==='object'){val=JSON.parse(el.value||'{}');assertSafe(val);if(!val||Array.isArray(val)||typeof val!=='object')throw Error('Expected JSON object.');}else if(type==='array'){val=!el.value.trim()&&types.includes('null')?null:parseList(el.value,s.items);}else if(el.value===''){val=types.includes('null')?null:undefined;}else if(type==='integer'||type==='number'){val=Number(el.value);if(!Number.isFinite(val)||(type==='integer'&&!Number.isInteger(val)))throw Error('Enter a valid '+type+'.');}else val=el.value;
 if(el.validity?.badInput)throw Error('Enter a valid number.');set(state,path,val);errorsAt(path);if(opts.change)opts.change(val);else update();}catch(e){errorsAt(path,id+': '+e.message);update();}});
 return f;
}
function fields(container,path,properties,opts={}){const grid=node('div','fields');for(const [k,s] of Object.entries(properties)){if(opts.skip?.includes(k)||s.const===false||!visible(path,k))continue;if(s.properties){const details=node('details');details.append(node('summary','',label(k)));fields(details,[...path,k],s.properties);container.append(details);}else grid.append(makeField([...path,k],s,{names:k==='energy_mode'?modeNames:k==='input_gradient_type'?{gradient:'Gradient (∂E/∂R)',force:'Force (−∂E/∂R)'}:undefined,change:opts.changes?.[k]}));}if(grid.childElementCount)container.prepend(grid);}
function section(parent,title,path,props,open=false,skip=[]){const d=node('details');d.open=open;d.append(node('summary','',title));const body=node('div');fields(body,path,props,{skip});d.append(body);parent.append(d);}
function visible(path,key){const group=path.join('.');if(group==='trainer'&&!flex()&&key.startsWith('max_')&&key.endsWith('_per_batch'))return false;if(group==='adapter_kwargs'){if(key==='input_units')return false;if(!numpy()&&['flex','max_qm','input_gradient_type',...unitKeys].includes(key))return false;if(numpy()&&key==='demean')return false;if(key==='max_qm'&&!flex())return false;}if(group==='optim'){if(['warmup_epochs','min_lr'].includes(key))return state.optim.schedule==='warmup_cosine';if(['plateau','exponential','mixed','exponential_restart'].includes(key))return key===state.optim.schedule;if(['max_lr','pct_start','div_factor','final_div_factor','anneal'].includes(key))return state.optim.schedule==='onecycle';}return true;}
function render(){invalid.clear();
 if(state.trainer.mode==='trainer0-staticv4')state.trainer.mode='trainer-staticv4';
 if(!state.trainer.mode)state.trainer.mode=flex()?'trainer-flex':'trainer-static';for(const id of ['selectors','model-fields','dataset-fields','adapter-fields','loss-fields','weight-fields','trainer-fields','optim-fields'])$(id).replaceChildren();
 $('selectors').append(makeField(['model','architecture'],{enum:Object.keys(archNames)},{names:archNames,change:arch=>{if(!flex()&&state.datasets){for(const key of ['datasets','energy_normalization','outlier_detection','storage','sampling','split'])delete state[key];}state.model=recommendedModel(state);state.trainer.export_script=!flex();state.trainer.out_dir='runs/'+published[arch];state.adapter_kwargs.flex=flex();state.adapter_kwargs.max_qm=flex()?null:500;state.adapter_kwargs.max_mm=numpy()?state.adapter_kwargs.max_mm:(state.adapter_kwargs.max_mm??5000);if(!flex())for(const k of Object.keys(state.trainer))if(k.startsWith('max_')&&k.endsWith('_per_batch'))state.trainer[k]=null;if(!state.trainer.resume_from&&!state.trainer.pretrained_from)applyRecommended(state);render();}}),makeField(['model','n_types'],P.model.properties.n_types,{help:'Blank = infer vocabulary capacity.'}));$('efficient').hidden=!egnn()||state.model.architecture.startsWith('egnn_v04');
 const branch=modelBranch(state.model.architecture);for(const [k,s] of Object.entries(branch))section($('model-fields'),label(k),['model',k],s.properties,k==='descriptor'||(k==='md_stability'&&state.model.md_stability?.enabled));section($('model-fields'),'Model validation',['model'],{validate_inputs:P.model.properties.validate_inputs});
 $('dataset-fields').append(makeField(['adapter'],{enum:['numpy_folder','charmmmndo97mts']},{names:{numpy_folder:'NumPy frame files (.npz)',charmmmndo97mts:'CHARMM MNDO97-MTS logs'},change:()=>{state.adapter_kwargs.max_mm=numpy()?null:5000;render();}}),makeField(['adapter_kwargs','energy_mode'],P.adapter_kwargs.properties.energy_mode,{names:modeNames,change:()=>{if(state.model.md_stability?.enabled&&!repulsionAllowed(state))Object.assign(state.model.md_stability,{repulsion:false,pair_readout:false,contact_pairs:'',core_switches:''});render();}}));
 const pathField=node('div','field wide');const pathLabel=node('label','','Input path(s) or glob(s)');pathLabel.htmlFor='input-path';const pathInput=node('textarea');pathInput.id='input-path';pathInput.value=Array.isArray(state.input)?state.input.join('\n'):state.input||'';pathInput.spellcheck=false;pathInput.addEventListener('input',()=>{const a=pathInput.value.split('\n').map(x=>x.trim()).filter(Boolean);state.input=a.length===1?a[0]:a;update();});pathField.append(pathLabel,pathInput,node('small','','One path per line; globs are expanded on the training host.'));if(!state.datasets)$('dataset-fields').append(pathField);dataRows($('dataset-fields'));
 const extraKeys=['datasets','energy_normalization','outlier_detection','split','sampling','storage'];
 const multi=node('details');multi.open=false;multi.append(node('summary','','Advanced multisystem JSON'));
 const detail=node('div','field wide');const ml=node('label','','Multisystem configuration (JSON)');ml.htmlFor='multisystem-json';const mt=node('textarea');mt.id='multisystem-json';mt.rows=12;mt.spellcheck=false;const current=Object.fromEntries(extraKeys.filter(k=>has(state,k)).map(k=>[k,state[k]]));mt.value=Object.keys(current).length?JSON.stringify(current,null,2):'';
 mt.placeholder=JSON.stringify({datasets:[{name:'system_A',input:'./data/A/*.npz'},{name:'system_B',input:'./data/B/*.npz'}],energy_normalization:{method:'atomic_reference',scale:'none'},outlier_detection:{enabled:false,group_by:'system_id'},split:{strategy:'stratified_system'},sampling:{strategy:'uniform_systems'},storage:{backend:'sharded',chunk_frames:128,shard_frames:256}},null,2);
 mt.addEventListener('input',()=>{try{const x=mt.value.trim()?JSON.parse(mt.value):{};assertSafe(x);if(!x||typeof x!=='object'||Array.isArray(x)||Object.keys(x).some(k=>!extraKeys.includes(k)))throw Error('Only multisystem configuration keys are permitted.');for(const k of extraKeys)delete state[k];Object.assign(state,x);errorsAt(['multisystem']);update();}catch(e){errorsAt(['multisystem'],e.message);update();}});
 const example=node('button','','Load multisystem example');example.type='button';example.addEventListener('click',()=>{mt.value=mt.placeholder;mt.dispatchEvent(new Event('input'));});detail.append(ml,mt,example,node('small','','Named sources override the ordinary input path. All sources must share a reference method/target. Use raw high, low or diff energy modes; disable legacy adapter outlier flags. Blank retains the original single-dataset pipeline.'));multi.append(detail);if(flex()&&numpy()&&state.datasets)$('dataset-fields').append(multi);

 const a=P.adapter_kwargs.properties,host=$('adapter-fields');
 const block=(title,keys)=>{host.append(node('h3','',title));fields(host,['adapter_kwargs'],Object.fromEntries(keys.map(k=>[k,a[k]])));};
 block('Units and label convention',[...unitKeys,'input_gradient_type','max_qm','max_mm','workers','progress_every']);
 if(!state.datasets){
 block('Outlier checks',['energy_outlier','energy_outlier_fence_k','grad_outlier','grad_outlier_fence_k','grad_outlier_metric']);
 host.append(node('p','','Check SCF convergence first. A 3.5 IQR fence is a starting point. Inspect rejected structures for genuine reactive geometries.'));
 }
 host.append(node('h3','','Energy target and centering'));
 host.append($('adapter_kwargs.energy_mode').closest('.field'));
 if(!state.datasets)fields(host,['adapter_kwargs'],{de_outlier:a.de_outlier,de_outlier_fence_k:a.de_outlier_fence_k});
 if(workflow==='fresh')host.append(makeField(['trainer','cleanup_only'],P.trainer.properties.cleanup_only,{title:'Stop after cleanup and save physical NumPy frames',help:'Writes clean/ and a manifest under the output folder. Uses eV, Å and positive gradients. No GPU or training required.'}));
 renderWorkflow();
 if(!state.trainer.pretrained_from&&!state.trainer.resume_from&&['egnn','egnn_flex'].includes(state.model.architecture)){
    action($('task'),'Use legacy v0.3 architecture and trainer',()=>{
       state.model=modelDefaults(state.model.architecture,true);
       delete state.model.md_stability;
       setTrainer(state,false);
       state.weight_schedule.w_grad_max=1;
    });
 }
 renderLosses();section($('weight-fields'),'Loss weighting',['weighting'],P.weighting.properties);section($('weight-fields'),'LR-dependent weighting',['weight_schedule'],P.weight_schedule.properties);section($('weight-fields'),'Custom masks',[],{masks:P.masks});
 const options=flex()?['trainer-flex','trainer-flexv4']:['trainer-static','trainer-staticv4'];
 const v4=state.trainer.mode?.endsWith('v4');
 const modeField=makeField(['trainer','mode'],{enum:options},{title:'Trainer',change:v=>{setTrainer(state,v.endsWith('v4'));render();}});
 modeField.querySelector('select').disabled=Boolean(state.trainer.resume_from||state.trainer.pretrained_from);
 $('trainer-fields').append(modeField);
 const keys=[...spatialKeys,'qm_top_k','qm_tail_fraction'];
 if(v4)section($('trainer-fields'),'Gradient weighting and diagnostics',['trainer'],Object.fromEntries(keys.map(k=>[k,P.trainer.properties[k]])),true);
 const t=P.trainer.properties, essentials=['device','out_dir','resume_from','pretrained_from','epochs','batch_size','species','seed','val_fraction','test_fraction','amp','num_workers','energy_stats_scope'];fields($('trainer-fields'),['trainer'],Object.fromEntries(essentials.filter(k=>k!=='resume_from'&&k!=='pretrained_from'||(k==='resume_from'?workflow==='resume':['script','transfer'].includes(workflow))).map(k=>[k,t[k]])));
 if(flex())section($('trainer-fields'),'Flexible batch budgets',['trainer'],Object.fromEntries(['max_qm_atoms_per_batch','max_qq_pairs_per_batch','max_qmmm_pairs_per_batch'].map(k=>[k,t[k]])),true);
 section($('trainer-fields'),'Advanced training, reporting & stopping',['trainer'],t,false,[...essentials,...transferKeys,'mode',...spatialKeys,...(v4?['qm_top_k','qm_tail_fraction']:[]),'max_qm_atoms_per_batch','max_qq_pairs_per_batch','max_qmmm_pairs_per_batch','dataparallel']);
 renderOptim();
 if(bundle&&workflow==='transfer'){
   for(const el of document.querySelectorAll('#architecture input,#architecture select,#architecture textarea'))el.disabled=true;
 }
 if(bundle&&['resume','script'].includes(workflow)){
   for(const el of document.querySelectorAll('#dataset input,#dataset select,#dataset textarea,#dataset button,#architecture input,#architecture select,#training [data-path],#optimization [data-path],#loss-section input,#loss-section select')){
     if(!['trainer.device','trainer.out_dir','trainer.epochs','trainer.resume_from','trainer.pretrained_from'].includes(el.id)&&(workflow==='resume'||el.closest('#dataset,#architecture')||['trainer.seed','trainer.test_fraction','trainer.val_fraction','trainer.species'].includes(el.id)))el.disabled=true;
   }
 }
 update();}
function resolvedLoss(k){const m=state.adapter_kwargs.energy_mode||'diff';const level=m.split('_')[0];return k==='qm_grad'?level==='diff'?'qm_dgrad':'qm_grad_'+level:k==='mm_grad'?level==='diff'?'mm_dgrad':'mm_grad_'+level:k==='mm_espgrad'?level==='diff'?'mm_espgrad_d':'mm_espgrad_'+level:k;}
function renderLosses(){for(const k of invalid.keys())if(k.startsWith('losses.'))invalid.delete(k);const root=$('loss-fields');root.replaceChildren();for(const k of new Set([...Object.keys(lossNames),...Object.keys(state.losses)])){const row=node('div','loss-row');const enabled=has(state.losses,k), cb=node('input');cb.type='checkbox';cb.id='loss-enable-'+k;cb.checked=enabled;const lab=node('label','checkbox-label',lossNames[k]||k);lab.htmlFor=cb.id;lab.prepend(cb);row.append(lab);cb.addEventListener('change',()=>{if(cb.checked)state.losses[k]={type:'mse',weight:1};else delete state.losses[k];renderLosses();update();});if(enabled){const p=P.losses.additionalProperties.properties;row.append(makeField(['losses',k,'type'],p.type),makeField(['losses',k,'weight'],p.weight),makeField(['losses',k,'beta'],p.beta,{help:'Huber only'}));}root.append(row);if(enabled&&resolvedLoss(k)!==k)root.append(node('p','muted','Target: '+resolvedLoss(k)));}}
function renderOptim(){const root=$('optim-fields');root.replaceChildren();fields(root,['optim'],P.optim.properties,{changes:{schedule:()=>{renderOptim();update();}}});}
function effective(){const c=clone(state);if(c.datasets)c.input=c.datasets.flatMap(d=>d.input);delete c.model.module;delete c.model.class;delete c.model.inputs;c.adapter=c.adapter==='numpy'?'numpy_folder':c.adapter;
 if(numpy()){migrateUnits(c.adapter_kwargs);c.adapter_kwargs.flex=flex();delete c.adapter_kwargs.demean;if(!flex())delete c.adapter_kwargs.max_qm;}else{delete c.adapter_kwargs.flex;delete c.adapter_kwargs.max_qm;delete c.adapter_kwargs.input_units;for(const k of unitKeys)delete c.adapter_kwargs[k];delete c.adapter_kwargs.input_gradient_type;delete c.adapter_kwargs.demean;}
 delete c.adapter_kwargs.exit_after_parse;delete c.trainer.dataparallel;if(!flex())for(const k of Object.keys(c.trainer))if(k.startsWith('max_')&&k.endsWith('_per_batch'))delete c.trainer[k];
 for(const k of ['plateau','exponential','mixed','exponential_restart'])if(c.optim.schedule!==k)delete c.optim[k];if(c.optim.schedule!=='onecycle')for(const k of ['max_lr','pct_start','div_factor','final_div_factor','anneal'])delete c.optim[k];
 return c;}
// Validation covers the schema features used by the built-in forms; backend JSON Schema validation is authoritative.
function schemaCheck(v,s,path,errors){if(v===undefined)return;const t=v===null?'null':Array.isArray(v)?'array':typeof v, types=Array.isArray(s.type)?s.type:[s.type];if(s.type&&!types.includes(t)&&!(types.includes('integer')&&Number.isInteger(v))){errors.push(path+' has the wrong type.');return;}if(s.enum&&!s.enum.includes(v))errors.push(path+' is not a supported value.');if(typeof v==='number'&&(!Number.isFinite(v)||(s.minimum!==undefined&&v<s.minimum)||(s.exclusiveMinimum!==undefined&&v<=s.exclusiveMinimum)||(s.maximum!==undefined&&v>s.maximum)||(s.exclusiveMaximum!==undefined&&v>=s.exclusiveMaximum)))errors.push(path+' is outside the allowed range.');if(t==='array'){if(s.minItems&&v.length<s.minItems)errors.push(path+' needs more entries.');if(s.uniqueItems&&new Set(v).size!==v.length)errors.push(path+' must contain unique entries.');if(s.items)v.forEach((item,i)=>schemaCheck(item,s.items,path+'['+i+']',errors));}if(t==='object'){for(const k of s.required||[])if(!has(v,k))errors.push(path+'.'+k+' is required.');for(const [k,item] of Object.entries(v)){if(s.properties?.[k])schemaCheck(item,s.properties[k],path+'.'+k,errors);else if(typeof s.additionalProperties==='object')schemaCheck(item,s.additionalProperties,path+'.'+k,errors);}}}
function validate(c){const e=[...invalid.values()],w=[];schemaCheck(c,S,'config',e);for(const [k,s] of Object.entries(modelBranch(c.model.architecture)))schemaCheck(c.model[k],s,'model.'+k,e);const t=c.trainer,a=c.adapter_kwargs,o=c.optim,m=c.model;
 if((t.curvature_weight||t.repulsion_weight)&&(!t.scan_file||m.architecture!=='egnn_v04'||!m.md_stability?.repulsion||!c.adapter_kwargs.energy_mode.startsWith('high')))e.push('Scans require a labelled scan file, static EGNN v0.4, high energy and the nuclear core.');
 const md=m.md_stability;
 if(t.adaptive_balance&&c.weighting?.uncertainty)e.push('Turn off uncertainty weighting for adaptive balancing.');
 if(t.mode&&!['trainer-'+(flex()?'flex':'static'),'trainer-'+(flex()?'flex':'static')+'v4'].includes(t.mode))e.push('Trainer layout must match architecture.');
 if(m.architecture.startsWith('egnn_v04')&&(!md?.enabled||!md.quintic_cutoff||m.descriptor.n_layers<1))e.push('EGNN v0.4 requires MD conditioning, quintic cutoff and at least one intrinsic layer.');
 if(md?.core_switches?.trim()){
   const seen=new Set();
   if(!md.enabled||!md.repulsion)e.push('Core switches require nuclear repulsion.');
   for(const row of md.core_switches.split(';')){
    const a=row.trim().split(/\s+/).map(Number),key=a.slice(0,2).sort().join(',');
    if(a.length!==4||a.some(x=>!Number.isFinite(x)||x<=0)||!a.slice(0,2).every(Number.isInteger)||a[2]>=a[3]||seen.has(key))e.push('Core switches require unique pairs and 0 < full < zero.');
    seen.add(key);
   }
 }
 if(md?.pair_readout||md?.contact_pairs?.trim()){
  if(!md.enabled||!md.repulsion||!repulsionAllowed(c))e.push('Pair energies require full unscaled MD training with repulsion.');
  const seen=new Set();
  if(md.contact_pairs?.trim())for(const row of md.contact_pairs.split(';')){
   const a=row.trim().split(/\s+/).map(Number),key=a.slice(0,2).sort().join(',');
   if(a.length!==4||a.some(x=>!Number.isFinite(x)||x<=0)||!a.slice(0,2).every(Number.isInteger)||seen.has(key))e.push('Check contact pairs for duplicate or invalid entries.');
   seen.add(key);
  }
 }
 if(md?.stretch_pairs){
   if(m.architecture!=='egnn'||!md.enabled||!md.repulsion||!repulsionAllowed(c))e.push('Stretch pairs require static MD E-GNN with repulsion and unscaled full energy.');
   const seen=new Set();
   for(const row of md.stretch_pairs.split(';')){
     const fields=row.trim().split(/\s+/),[i,j,r,k]=fields.map(Number),key=[Math.min(i,j),Math.max(i,j)].join('-');
     if(fields.length!==4||!fields.slice(0,2).every(v=>/^\d+$/.test(v))||i<1||j<1||i===j||seen.has(key)||![r,k].every(v=>Number.isFinite(v)&&v>0))e.push('Enter unique positive stretch pairs as i j onset k.');
     seen.add(key);
   }
 }
 if(workflow==='resume'&&!t.resume_from)e.push('Select a checkpoint path.');
 if(['transfer','script'].includes(workflow)&&!t.pretrained_from)e.push('Select source weights.');
 if(c.datasets?.some(d=>!d.name?.trim()||!d.input?.length))e.push('Complete the name and path for each system.');
 if(c.optim.schedule==='warmup_cosine'&&((c.optim.warmup_epochs??5)>=t.epochs||(c.optim.min_lr??1e-6)>=c.optim.lr))e.push('Check warmup length and minimum learning rate.');
 if(o.schedule==='exponential_restart'){
   const r=merge(defaults(P.optim.properties.exponential_restart),o.exponential_restart), target=r.restart_lr??o.lr;
   if(!(r.min_lr<=o.lr&&r.min_lr<target))e.push('Restart schedule: min LR must not exceed initial LR and must be below restart LR.');
   if(r.max_restarts>0){w.push('LR restarts preserve current weights and optimizer moments. Early stopping waits until the restart budget is exhausted; goal stopping is unchanged.');if(target<o.lr)w.push('The first LR restart waits until LR has decayed below the selected restart LR.');}
   if(c.weight_schedule.w_grad_max!==c.weight_schedule.w_ene)w.push('The LR-dependent loss weight schedule also restarts at its maximum gradient multiplier.');
 }
 if(c.weight_schedule.w_grad_max>10)w.push('The gradient multiplier compounds the individual loss weights. Inspect clipping and task norms.');
  if(bundle&&workflow==='resume'&&['onecycle','warmup_cosine'].includes(bundle.resolved.optim.schedule)&&t.epochs!==bundle.resolved.trainer.epochs)e.push('Keep the saved epoch horizon for this scheduler.');
 if(t.resume_from&&t.pretrained_from)e.push('Choose resume or pretrained, not both.');if((t.resume_from||t.pretrained_from)&&t.overwrite)e.push('Restart requires overwrite=false and a new output directory.');if((!c.input||(Array.isArray(c.input)&&!c.input.length))&&!c.datasets?.length)e.push('Enter at least one input path or named dataset.');if(['datasets','energy_normalization','outlier_detection','split','sampling','storage'].some(k=>has(c,k))){if(!numpy())e.push('Multisystem data currently require the NumPy adapter.');if(a.energy_outlier||a.de_outlier||a.grad_outlier)e.push('Disable legacy adapter outlier flags for the multisystem pipeline.');if(t.energy_stats_scope!=='train')e.push('Multisystem statistics must be fit on train.');if(c.datasets&&new Set(c.datasets.map(d=>d.name)).size!==c.datasets.length)e.push('Dataset names must be unique.');}if(!a.energy_mode)e.push('Choose an energy mode.');if(!Object.keys(c.losses).length||!Object.values(c.losses).some(x=>(x.weight??1)>0))e.push('Enable at least one loss with positive weight.');
 if(!(t.val_fraction>0&&t.test_fraction>=0&&t.val_fraction+t.test_fraction<1))e.push('Validation fraction must be > 0; test fraction ≥ 0; sum < 1.');for(const k of ['epochs','batch_size','progress_every','print_every'])if(t[k]!==undefined&&!(Number.isInteger(t[k])&&t[k]>0))e.push('trainer.'+k+' must be a positive integer.');
 if(!numpy()&&(!Number.isInteger(a.max_mm)||a.max_mm<0))e.push('CHARMM max_mm must be a nonnegative integer.');if(numpy()&&flex()&&a.max_qm!==null&&a.max_qm!==undefined&&a.max_qm<1)e.push('max_qm must be positive or null.');
 const sizes=[m.n_types,m.descriptor?.n_types,m.esp?.n_types,m.fitting_net?.n_types].filter(x=>x!==undefined);if(new Set(sizes).size>1)e.push('All explicit n_types settings must agree.');if(t.species&&t.species.length===0)e.push('Species must be null or a nonempty list.');if(t.species&&t.species.some(z=>!Number.isInteger(z)||z<=0))e.push('Atomic numbers must be positive integers.');if(t.species&&new Set(t.species).size!==t.species.length)e.push('Species vocabulary contains duplicates.');if(t.species&&sizes.length&&sizes[0]<t.species.length)e.push('n_types is too small for the species vocabulary.');
 const level=a.energy_mode?.split('_')[0];for(const k of Object.keys(c.losses)){if(k==='dE'&&level!=='diff')e.push('dE requires a delta mode.');for(const suffix of ['high','low'])if(k.endsWith('_'+suffix)&&level!==suffix)e.push(k+' conflicts with the energy mode.');if((k.endsWith('_dgrad')||k==='mm_espgrad_d')&&level!=='diff')e.push(k+' requires a delta mode.');if(k==='mm_esp'&&!numpy())e.push('The CHARMM log adapter does not supply scalar MM-site ESP labels.');}
 if(level==='diff'&&a.compute_deltas===false&&Object.keys(c.losses).some(k=>k.includes('grad')))e.push('Delta-gradient supervision requires compute_deltas=true.');
 if(t.monitor!=='val_unw'&&(!t.monitor?.startsWith('rmse:')||!has(c.losses,t.monitor.slice(5))))e.push('Monitor must be val_unw or rmse:<enabled loss key>.');if(t.goal_stop?.enabled){const g=t.goal_stop;if(!Object.keys(g.thresholds||{}).length)e.push('Goal stop needs at least one threshold.');for(const k of Object.keys(g.thresholds||{}))if(!has(c.losses,k))e.push('Goal threshold must name an enabled loss: '+k);}
 if(!(o.lr>0))e.push('Learning rate must be positive.');if(o.schedule==='onecycle'&&!(o.pct_start>0&&o.pct_start<1))e.push('OneCycle pct_start must be between 0 and 1.');
 if(egnn()&&m.md_stability?.enabled){if(!m.validate_inputs)e.push('MD conditioning requires validate_inputs=true.');if(!m.descriptor?.smooth_message_cutoff||m.descriptor.kmax!==0)e.push('MD stability requires smooth messages and kmax=0.');if(m.descriptor.act==='relu'||t.amp!=='off')e.push('MD stability requires a smooth activation and AMP off.');if(m.md_stability.repulsion&&!repulsionAllowed(c))e.push('Disable full nuclear repulsion for delta or scaled energy targets.');for(const aliases of [['energy','dE'],['qm_grad','qm_grad_high','qm_grad_low','qm_dgrad'],['mm_grad','mm_grad_high','mm_grad_low','mm_dgrad','mm_espgrad','mm_esp_grad','mm_espgrad_high','mm_espgrad_low','mm_espgrad_d']])if(!aliases.some(k=>c.losses[k]&&(c.losses[k].weight??1)>0))e.push('MD conditioning requires positive supervision for '+aliases[0]+'.');if(m.md_stability.repulsion&&!(m.md_stability.repulsion_on<m.md_stability.repulsion_off))e.push('Repulsive switch requires on < off.');}if(egnn()&&m.md_stability?.enabled&&t.resume_from)w.push('Use a fresh run when enabling MD conditioning; resume only from the identical architecture and settings.');if(!flex()&&t.export_script&&egnn())w.push('For physical units use model_md.pt and verify metadata and force convention.');if(!flex()&&t.export_script&&!egnn())w.push('DPMM uses the legacy export; check physical energy/gradient scaling before physical-unit deployment.');if(level==='diff')w.push('Delta models require the reference Hamiltonian during MD; do not deploy as a full potential.');if(egnn()&&m.descriptor?.smooth_message_cutoff!==true)w.push('Legacy cutoff can give discontinuous messages; enable smooth_message_cutoff for new MD-oriented models.');if(egnn()&&m.descriptor?.kmax>0)w.push('kmax can introduce neighbor-switching discontinuities.');if(flex()&&a.energy_outlier)w.push('Global energy outlier filtering can reject distinct chemical compositions.');if(t.device==='cpu'&&t.amp!=='off')e.push('CPU training requires AMP off.');if(egnn()&&m.local_mm?.enabled&&!m.local_mm.use_scalar&&!m.local_mm.use_vector)e.push('Enable a scalar or vector local MM path.');if(!egnn()){for(const name of ['descriptor','esp','fitting_net']){const q=m[name],widths=q?.neuron||[];if(widths.length){for(let i=1;i<widths.length;i++)if(widths[i]!==widths[i-1]&&widths[i]!==2*widths[i-1])e.push(name+' residual widths must remain equal or double.');if(q.axis_neuron!==undefined&&q.axis_neuron>widths.at(-1))e.push(name+' axis_neuron exceeds the last embedding width.');}}}else{const widths=m.fitting_net?.neuron||[];for(let i=1;i<widths.length;i++)if(widths[i]!==widths[i-1]&&widths[i]!==2*widths[i-1])e.push('Fitting residual widths must remain equal or double.');}if(t.amp!=='off')w.push('AMP needs derivative-accuracy validation on your GPU.');if(flex()&&t.export_script)w.push('Flexible TorchScript export has not been validated.');if(!numpy())w.push('CHARMM input is padded by its adapter; the flexible trainer trims trailing padding.');return {errors:[...new Set(e)],warnings:[...new Set(w)]};}
function yamlString(v,indent=0){const pad=' '.repeat(indent);const scalar=x=>x===null?'null':typeof x==='string'?JSON.stringify(x):typeof x==='number'&&/e/i.test(String(x))?String(x).replace(/^(-?\d+)e/i,'$1.0e'):String(x);const nested=x=>x!==null&&typeof x==='object'&&Object.keys(x).length>0;const simple=x=>x!==null&&typeof x==='object'?Array.isArray(x)?'[]':'{}':scalar(x);const key=x=>/^[A-Za-z_][A-Za-z0-9_-]*$/.test(x)&&!['null','true','false','yes','no','on','off','y','n'].includes(x.toLowerCase())?x:JSON.stringify(x);if(Array.isArray(v))return v.map(x=>pad+'-'+(nested(x)?'\n'+yamlString(x,indent+2):' '+simple(x))).join('\n');return Object.entries(v).map(([k,x])=>pad+key(k)+':'+(nested(x)?'\n'+yamlString(x,indent+2):' '+simple(x))).join('\n');}
function update(){presetInfo();
 const skip=!!state.trainer.cleanup_only;
 $('optimization').hidden=skip;
 $('loss-section').hidden=skip;
 $('run-command').title=skip?'Data cleanup only':'Train';
 const c=effective();const {errors,warnings}=validate(c);currentErrors=errors;currentYAML='# MLP-QMMM v0.4.2.post1 configuration · generated locally\n'+yamlString(outputConfig(c))+'\n';$('yaml').textContent=currentYAML;$('messages').replaceChildren(...errors.map(x=>node('div','error',x)),...warnings.map(x=>node('div','warning',x)));$('status').textContent=errors.length?errors.length+' issue'+(errors.length===1?'':'s'):'Ready to export';$('status').classList.toggle('bad',!!errors.length);$('download').disabled=$('copy').disabled=!!errors.length;$('check-command').textContent='mlp-qmmm config.yaml --strict-schema --check-config';$('run-command').textContent='python -m mlp_qmmm.b_training'+(flex()?'_flex':'')+' config.yaml';}
function download(text,name,type){const url=URL.createObjectURL(new Blob([text],{type})), a=node('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$('download').addEventListener('click',()=>{if(!currentErrors.length)download(currentYAML,'config.yaml','text/yaml');});$('copy').addEventListener('click',async()=>{if(currentErrors.length)return;try{await navigator.clipboard.writeText(currentYAML);$('copy').textContent='Copied';}catch{const range=document.createRange();range.selectNodeContents($('yaml'));const sel=window.getSelection();sel.removeAllRanges();sel.addRange(range);$('copy').textContent='Selected — press Ctrl/Cmd+C';}setTimeout(()=>$('copy').textContent='Copy',1800);});
$('recommended').addEventListener('click',()=>{if(state.trainer.resume_from||state.trainer.pretrained_from)return;applyRecommended(state);render();});$('defaults').addEventListener('click',()=>{state.model=modelDefaults(state.model.architecture);render();});$('efficient').addEventListener('click',()=>{if(egnn()){state.model=modelDefaults(state.model.architecture,true);render();}});$('reset').addEventListener('click',()=>{bundle=null;workflow='fresh';state=initial();render();});$('save-json').addEventListener('click',()=>download(JSON.stringify(outputConfig(effective()),null,2)+'\n','config.json','application/json'));
$('load-json').addEventListener('change',async ev=>{try{const f=ev.target.files[0];if(!f)return;const incoming=JSON.parse(await f.text());assertSafe(incoming);if(incoming.model)incoming.model.architecture=internal(incoming.model.architecture);if(!incoming||!has(archNames,incoming.model?.architecture))throw Error('Choose a JSON configuration with a built-in architecture.');if(!['numpy','numpy_folder','charmmmndo97mts'].includes(incoming.adapter))throw Error('Unsupported adapter.');const base=legacyInitial();base.model=modelDefaults(incoming.model.architecture);base.losses={};if(incoming.adapter==='numpy'||incoming.adapter==='numpy_folder'){incoming.adapter_kwargs=migrateUnits(incoming.adapter_kwargs||{});}bundle=null;workflow=incoming.trainer?.resume_from?'resume':incoming.trainer?.pretrained_from?(incoming.trainer.preserve_split?'script':'transfer'):'fresh';state=merge(base,incoming);if(workflow==='transfer')state.trainer.finetuner??='full';if(incoming.adapter==='numpy')state.adapter='numpy_folder';if(!numpy()){if(state.adapter_kwargs.max_mm===null)state.adapter_kwargs.max_mm=5000;}render();}catch(e){$('messages').prepend(node('div','error','Cannot load JSON: '+e.message));}finally{ev.target.value='';}});
render();

$('profile-in').onchange=async ev=>{
 try{
  const p=JSON.parse(await ev.target.files[0].text());assertSafe(p);
  if(!Array.isArray(p.rows)||!Array.isArray(p.species))throw Error('Select a profile JSON.');
  $('agent-summary').textContent=p.frames+' frames · Z '+p.species.join(', ')+' · '+p.duplicates+' duplicate geometries · '+p.flagged+' flagged · '+(p.requires_flex?'Flex required':'Fixed species sequence')+'. Check system and atom mapping before training.';
 }catch(err){$('agent-summary').textContent=err.message;}
};
$('profile-job').onclick=()=>{
 const c=outputConfig(effective()),a=c.adapter_kwargs;
 if(!numpy()||c.datasets){$('agent-summary').textContent='Profile one NumPy source at a time.';return;}
 const units={};for(const k of ['energy_unit','gradient_unit','coordinate_unit','input_gradient_type'])units[k]=a[k];
 download(yamlString({input:c.input,units})+'\n','profile.yaml','text/yaml');
};
$('ensemble-job').onclick=()=>{
 const training=outputConfig(effective());
 const seeds=$('agent-seeds').value.split(',').map(x=>x.trim().length?Number(x):NaN);
 if(currentErrors.length||workflow!=='fresh'||training.trainer.cleanup_only||seeds.length<2||new Set(seeds).size!==seeds.length||seeds.some(n=>!Number.isInteger(n)||n<0||n>4294967295)){
  $('agent-summary').textContent='Choose valid fresh training with at least two different nonnegative 32-bit seeds.';return;
 }
 delete training.trainer.save_path;delete training.trainer.progress_txt;
 download(yamlString({training,seeds,out_dir:training.trainer.out_dir+'_ensemble'})+'\n','ensemble.yaml','text/yaml');
};
