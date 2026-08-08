# ==============================================================================
# DefectForge: End-to-End Diffusion Pipeline for Industrial Defects
# SINGLE-FILE KAGGLE SCRIPT (Complete with Training Pipeline)
# ==============================================================================
# Instructions:
# 1. Kaggle Notebook → Set Accelerator to GPU T4 x2
# 2. Paste this entire script into a cell and run
# 3. Click the gradio.live link to open the UI
# ==============================================================================

import os
import json
import time
import shutil
import glob
import cv2
import numpy as np
# pyrefly: ignore [missing-import]
import torch
import gradio as gr
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from datetime import datetime

print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available(): print(f"GPU: {torch.cuda.get_device_name(0)}")

# ==============================================================================
# 1. QUALITY FILTER
# ==============================================================================
class QualityFilter:
    @staticmethod
    def evaluate(original_img, generated_img, mask):
        orig_gray = cv2.cvtColor(original_img, cv2.COLOR_RGB2GRAY)
        gen_gray = cv2.cvtColor(generated_img, cv2.COLOR_RGB2GRAY)
        score, diff = ssim(orig_gray, gen_gray, full=True)
        return score, 0.40 < score < 0.99, diff

    @staticmethod
    def generate_heatmap(diff, original_img):
        diff = (diff * 255).astype("uint8")
        return cv2.addWeighted(original_img, 0.5, cv2.applyColorMap(cv2.bitwise_not(diff), cv2.COLORMAP_JET), 0.5, 0)

# ==============================================================================
# 2. DEFECT GENERATOR (Stable Diffusion Inpainting)
# ==============================================================================
DEFECT_PROMPTS = {
    "bottle": "a cracked glass bottle with visible damage, scratches, and surface defects, industrial inspection photo, high resolution",
    "hazelnut": "a damaged hazelnut with visible holes, cracks, and surface defects, industrial inspection photo, high resolution",
    "cable": "a damaged electrical cable with cut insulation and exposed wires, industrial inspection photo",
    "capsule": "a pharmaceutical capsule with cracks, dents, and surface contamination, industrial inspection photo",
    "carpet": "a carpet with visible stains, holes, and thread damage, industrial inspection photo",
    "grid": "a metal grid with bent wires and structural defects, industrial inspection photo",
    "leather": "a leather surface with cuts, scratches, and color defects, industrial inspection photo",
    "metal_nut": "a metal nut with scratches, corrosion, and surface defects, industrial inspection photo",
    "pill": "a pharmaceutical pill with cracks, contamination, and color defects, industrial inspection photo",
    "screw": "a metal screw with thread damage and surface defects, industrial inspection photo",
    "tile": "a ceramic tile with cracks, chips, and glaze defects, industrial inspection photo",
    "toothbrush": "a toothbrush with missing bristles and structural defects, industrial inspection photo",
    "transistor": "a transistor with bent leads and damaged packaging, industrial inspection photo",
    "wood": "a wood surface with holes, scratches, and stain defects, industrial inspection photo",
    "zipper": "a zipper with broken teeth and fabric defects, industrial inspection photo",
}
SEVERITY_CONFIG = {
    "Low": {"num_inference_steps": 50, "guidance_scale": 3.0, "strength": 0.5, "mask_dilation": 0},
    "Medium": {"num_inference_steps": 30, "guidance_scale": 5.0, "strength": 0.7, "mask_dilation": 2},
    "High": {"num_inference_steps": 20, "guidance_scale": 7.5, "strength": 0.9, "mask_dilation": 5},
}

class DefectGenerator:
    MODEL_ID = "runwayml/stable-diffusion-inpainting"
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipe = None; self._model_loaded = False
        print(f"[DefectGenerator] Device: {self.device}")
    def _load_model(self):
        if self._model_loaded: return
        print(f"[DefectGenerator] Loading {self.MODEL_ID}...")
        try:
            # pyrefly: ignore [missing-import]
            from diffusers import StableDiffusionInpaintPipeline
            dtype = torch.float16 if self.device=="cuda" else torch.float32
            variant = "fp16" if self.device=="cuda" else None
            self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
                self.MODEL_ID, torch_dtype=dtype, variant=variant,
                safety_checker=None, requires_safety_checker=False).to(self.device)
            if self.device=="cuda":
                try: self.pipe.enable_xformers_memory_efficient_attention()
                except: pass
            self._model_loaded = True; print("[DefectGenerator] Model loaded!")
        except Exception as e:
            print(f"[DefectGenerator] Error: {e}"); self._model_loaded = False
    def generate(self, img, mask, category="bottle", severity="Medium"):
        cfg = SEVERITY_CONFIG.get(severity, SEVERITY_CONFIG["Medium"])
        h, w = img.shape[:2]
        if cfg["mask_dilation"]>0:
            mask = cv2.dilate(mask.astype(np.uint8), np.ones((cfg["mask_dilation"],cfg["mask_dilation"]),np.uint8), iterations=1)
        self._load_model()
        if self._model_loaded and self.pipe:
            inp = Image.fromarray(img).resize((512,512),Image.LANCZOS)
            mp = Image.fromarray(mask).resize((512,512),Image.NEAREST)
            prompt = DEFECT_PROMPTS.get(category, f"a damaged {category} with visible defects")
            with torch.inference_mode():
                res = self.pipe(prompt=prompt, negative_prompt="perfect,clean,undamaged,blurry,cartoon,text",
                    image=inp, mask_image=mp, num_inference_steps=cfg["num_inference_steps"],
                    guidance_scale=cfg["guidance_scale"], strength=cfg["strength"])
            return np.array(res.images[0].resize((w,h),Image.LANCZOS)), mask
        # Fallback
        noise = cv2.GaussianBlur(np.random.normal(0,50,img.shape).astype(np.float32),(5 if severity=="High" else 3,)*2,0)
        tex = np.clip(img.astype(np.float32)-np.abs(noise)*(cfg["guidance_scale"]/2),0,255).astype(np.uint8)
        m3 = np.expand_dims(mask.astype(np.float32)/255,axis=-1)
        return (img*(1-m3)+tex*m3).astype(np.uint8), mask

# ==============================================================================
# 3. DOWNSTREAM PIPELINE
# ==============================================================================
DATASET_ROOT = "./synthetic_dataset"
METADATA_FILE = "generation_log.json"

def _load_log():
    p = os.path.join(DATASET_ROOT, METADATA_FILE)
    if os.path.exists(p):
        try:
            with open(p) as f: return json.load(f)
        except: pass
    return []

def save_to_dataset(orig, synth, mask, cat, sev, score, passed):
    for sub in ["images","masks","originals"]: os.makedirs(os.path.join(DATASET_ROOT,cat,sub),exist_ok=True)
    eid = f"{cat}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    Image.fromarray(synth).save(os.path.join(DATASET_ROOT,cat,"images",f"{eid}.png"))
    Image.fromarray(mask.astype(np.uint8)).save(os.path.join(DATASET_ROOT,cat,"masks",f"{eid}_mask.png"))
    Image.fromarray(orig).save(os.path.join(DATASET_ROOT,cat,"originals",f"{eid}_original.png"))
    log = _load_log()
    log.append({"id":eid,"category":cat,"severity":sev,"quality_score":float(score),"passed_filter":bool(passed),"timestamp":datetime.now().isoformat()})
    with open(os.path.join(DATASET_ROOT,METADATA_FILE),"w") as f: json.dump(log,f,indent=2)
    return eid

def generate_augmentation_report(orig,mask,synth,heatmap,score,passed,cat,sev):
    fig,axes=plt.subplots(1,4,figsize=(20,5))
    fig.suptitle(f"DefectForge: {cat.title()} | {sev}",fontsize=16,fontweight="bold",y=1.02)
    for ax,im,t,c in zip(axes,[orig,mask,synth,cv2.cvtColor(heatmap,cv2.COLOR_BGR2RGB)],
        ["Original","Mask","Synthetic",f"SSIM:{score:.3f}|{'PASS' if passed else 'FAIL'}"],
        ["#2196F3","#FF9800","#4CAF50","#4CAF50" if passed else "#F44336"]):
        ax.imshow(im,cmap="gray" if im.ndim==2 else None); ax.set_title(t,fontweight="bold",color=c); ax.axis("off")
    plt.tight_layout(); return fig

def run_anomaly_score(orig,synth,mask):
    if orig.shape!=synth.shape: synth=cv2.resize(synth,(orig.shape[1],orig.shape[0]))
    mb=(mask>127).astype(np.float32) if mask.max()>1 else mask.astype(np.float32)
    d=np.abs(orig.astype(np.float32)-synth.astype(np.float32))
    dn=np.mean(d,axis=2)/(np.mean(d,axis=2).max()+1e-8); am=dn*mb; mp=mb.sum()
    ps=am.sum()/mp if mp>0 else 0
    hs=0
    for c in range(3):
        oc,sc=orig[:,:,c][mb>0],synth[:,:,c][mb>0]
        if len(oc)>0:
            oh,sh=np.histogram(oc,64)[0].astype(np.float32),np.histogram(sc,64)[0].astype(np.float32)
            hs+=1-np.sum(np.sqrt((oh/(oh.sum()+1e-8))*(sh/(sh.sum()+1e-8))))
    hs/=3
    oe,se=cv2.Canny(cv2.cvtColor(orig,cv2.COLOR_RGB2GRAY),50,150).astype(np.float32),cv2.Canny(cv2.cvtColor(synth,cv2.COLOR_RGB2GRAY),50,150).astype(np.float32)
    ec=abs((se*mb).sum()-(oe*mb).sum())/(mp*255) if mp>0 else 0
    s=np.clip(.5*ps+.3*hs+.2*ec,0,1)
    ov=cv2.addWeighted(orig,.4,cv2.applyColorMap((am*255).astype(np.uint8),cv2.COLORMAP_INFERNO),.6,0)
    v="REALISTIC" if s>=.3 else "MODERATE" if s>=.15 else "WEAK"
    return s,ov,f"Score:{s:.4f} | Pixel:{ps:.4f} | Color:{hs:.4f} | Edge:{ec:.4f} | {v}"

def get_dataset_stats():
    log=_load_log()
    if not log:
        fig,ax=plt.subplots(figsize=(8,4));ax.text(.5,.5,"No data yet.",ha="center",va="center",fontsize=16);ax.axis("off")
        return "No data.",fig
    t,p=len(log),sum(1 for e in log if e.get("passed_filter"))
    sc=[e.get("quality_score",0) for e in log]
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    axes[0].hist(sc,20,color="#2196F3");axes[0].set_title("Quality Distribution")
    axes[1].pie([p,t-p],labels=[f"Pass({p})",f"Fail({t-p})"],colors=["#4CAF50","#F44336"],autopct="%1.1f%%");axes[1].set_title("Pass Rate")
    plt.tight_layout()
    return f"Total:{t} | Passed:{p}({p/t*100:.1f}%) | Avg SSIM:{np.mean(sc):.3f}",fig

def generate_pipeline_flowchart():
    fig,ax=plt.subplots(figsize=(14,4));ax.axis("off")
    steps=["1.Upload\nImage","2.Draw\nMask","3.Diffusion\nInpainting","4.SSIM\nQuality Gate","5.Save to\nDataset","6.Train\nPatchCore","7.Compare\nMetrics"]
    colors=["#2196F3","#FF9800","#9C27B0","#F44336","#4CAF50","#00BCD4","#E91E63"]
    for i,(s,c) in enumerate(zip(steps,colors)):
        x=i*1.35+.5
        ax.add_patch(plt.Rectangle((x-.55,.2),1.1,.6,facecolor=c+'22',edgecolor=c,lw=2,zorder=5))
        ax.text(x,.5,s,ha="center",va="center",fontsize=9,fontweight="bold",color=c)
        if i<len(steps)-1: ax.annotate("",xy=(x+.6,.5),xytext=(x+.75,.5),arrowprops=dict(arrowstyle="->",color="gray",lw=1.5))
    ax.set_xlim(-.2,10);ax.set_ylim(0,1);ax.set_title("DefectForge Pipeline",fontsize=14,fontweight="bold");plt.tight_layout()
    return fig

# ==============================================================================
# 4. PATCHCORE TRAINING PIPELINE
# ==============================================================================
MVTEC_PATH = "/kaggle/working/mvtec"
training_results = {}

def download_mvtec_dataset():
    if os.path.exists(MVTEC_PATH):
        cats=[d for d in os.listdir(MVTEC_PATH) if os.path.isdir(os.path.join(MVTEC_PATH,d))]
        return f"Dataset exists at {MVTEC_PATH}\nCategories: {', '.join(cats)}"
    try:
        # pyrefly: ignore [missing-import]
        import kagglehub
        print("Downloading MVTec AD...")
        dp=kagglehub.dataset_download("ipythonx/mvtec-ad")
        rp=os.path.join(dp,"mvtec_anomaly_detection")
        if not os.path.exists(rp): rp=dp
        print("Copying to writable dir...")
        shutil.copytree(rp,MVTEC_PATH)
        cats=[d for d in os.listdir(MVTEC_PATH) if os.path.isdir(os.path.join(MVTEC_PATH,d))]
        return f"Download complete!\nCategories: {', '.join(cats)}"
    except Exception as e:
        return f"Error: {e}"

def inject_synthetic_into_mvtec(category):
    sd=os.path.join(DATASET_ROOT,category,"images")
    md=os.path.join(DATASET_ROOT,category,"masks")
    if not os.path.exists(sd): return 0,f"No synthetic images for '{category}'"
    imgs=glob.glob(os.path.join(sd,"*.png"))
    if not imgs: return 0,"No images found"
    td=os.path.join(MVTEC_PATH,category,"test","synthetic_defect")
    gd=os.path.join(MVTEC_PATH,category,"ground_truth","synthetic_defect")
    os.makedirs(td,exist_ok=True);os.makedirs(gd,exist_ok=True)
    c=0
    for ip in imgs:
        fn=os.path.basename(ip);mfn=fn.replace(".png","_mask.png");mp=os.path.join(md,mfn)
        shutil.copy2(ip,os.path.join(td,f"{c:03d}.png"))
        if os.path.exists(mp): shutil.copy2(mp,os.path.join(gd,f"{c:03d}_mask.png"))
        else: Image.new("L",Image.open(ip).size,255).save(os.path.join(gd,f"{c:03d}_mask.png"))
        c+=1
    return c,f"Injected {c} synthetic images into MVTec/{category}/test/synthetic_defect/"

def train_patchcore(category,run_name="baseline",max_epochs=1):
    try:
        # pyrefly: ignore [missing-import]
        from anomalib.engine import Engine
        # pyrefly: ignore [missing-import]
        from anomalib.models import Patchcore
        # pyrefly: ignore [missing-import]
        from anomalib.data import MVTecAD
    except ImportError as e: return {"error":f"Anomalib not installed: {e}"}
    if not os.path.exists(os.path.join(MVTEC_PATH,category)): return {"error":f"'{category}' not in dataset"}
    print(f"\n{'='*60}\nTraining PatchCore [{run_name}]: {category}\n{'='*60}")
    model=Patchcore(backbone="wide_resnet50_2")
    dm=MVTecAD(root=MVTEC_PATH,category=category,train_batch_size=8,eval_batch_size=8,num_workers=2)
    engine=Engine(default_root_dir=f"./results_{run_name}",max_epochs=max_epochs,devices=1,
        accelerator="gpu" if torch.cuda.is_available() else "cpu")
    engine.fit(model=model,datamodule=dm)
    res=engine.test(model=model,datamodule=dm)
    metrics={}
    if res and len(res)>0:
        for k,v in res[0].items():
            metrics[k.replace("test/","").replace("_"," ").title()]=float(v) if isinstance(v,(int,float)) else v
    training_results[run_name]=metrics
    return metrics

def generate_comparison_plot():
    if not training_results:
        fig,ax=plt.subplots(figsize=(8,5));ax.text(.5,.5,"No results yet.",ha="center",va="center",fontsize=16);ax.axis("off");return fig
    fig,ax=plt.subplots(figsize=(12,6))
    runs=list(training_results.keys())
    if len(runs)==1:
        m=training_results[runs[0]];ks=[k for k in m if isinstance(m[k],(int,float))];vs=[m[k] for k in ks]
        bars=ax.bar(ks,vs,color=plt.cm.Set2(np.linspace(0,1,len(ks))))
        for b in bars: ax.text(b.get_x()+b.get_width()/2,b.get_height()+.01,f"{b.get_height():.3f}",ha="center")
        ax.set_title(f"PatchCore: {runs[0]}",fontsize=14,fontweight="bold")
    else:
        b1,b2=training_results.get(runs[0],{}),training_results.get(runs[1],{})
        ks=sorted(set(list(b1)+list(b2)));ks=[k for k in ks if isinstance(b1.get(k,0),(int,float))]
        x=np.arange(len(ks));w=.35
        r1=ax.bar(x-w/2,[b1.get(k,0) for k in ks],w,label=runs[0],color="#2196F3",alpha=.85)
        r2=ax.bar(x+w/2,[b2.get(k,0) for k in ks],w,label=runs[1],color="#4CAF50",alpha=.85)
        for b in r1: ax.text(b.get_x()+b.get_width()/2,b.get_height()+.01,f"{b.get_height():.3f}",ha="center",fontsize=9)
        for b in r2: ax.text(b.get_x()+b.get_width()/2,b.get_height()+.01,f"{b.get_height():.3f}",ha="center",fontsize=9)
        ax.set_xticks(x);ax.set_xticklabels(ks,rotation=30,ha="right");ax.legend(fontsize=12)
        ax.set_title("Real-Only vs Real+Synthetic",fontsize=14,fontweight="bold")
    ax.set_ylim(0,1.15);ax.set_ylabel("Score");plt.tight_layout();return fig

# ==============================================================================
# 5. GRADIO APP
# ==============================================================================
generator = DefectGenerator()

def generate_defect_flow(image_data,cat,sev,progress=gr.Progress()):
    if not image_data or not isinstance(image_data,dict) or not image_data.get("background"):
        return (None,)*7+("Upload image & draw mask.",)+(None,)*5
    base=np.array(Image.open(image_data["background"]).convert("RGB"))
    layers=image_data.get("layers",[])
    if layers:
        try:
            l=np.array(Image.open(layers[0]))
            mask=l[:,:,3] if l.shape[-1]==4 else np.mean(l,axis=-1).astype(np.uint8)
        except: mask=np.zeros(base.shape[:2],dtype=np.uint8)
    else: mask=np.zeros(base.shape[:2],dtype=np.uint8)
    if mask.max()==0: return (None,)*7+("Draw a mask first.",)+(None,)*5
    progress(.3,desc="Running Stable Diffusion...")
    synth,um=generator.generate(base,mask,category=cat,severity=sev)
    progress(.7,desc="Evaluating...")
    sc,pa,dm=QualityFilter.evaluate(base,synth,um)
    hm=QualityFilter.generate_heatmap(dm,base)
    _,ao,ar=run_anomaly_score(base,synth,um)
    af=generate_augmentation_report(base,um,synth,hm,sc,pa,cat,sev)
    progress(1.0,desc="Done!")
    return (um,synth,hm,f"SSIM:{sc:.3f}|{'PASS' if pa else 'FAIL'}",ao,ar,af,"Done!",base,synth,um,sc,pa)

def save_gen(o,s,m,cat,sev,sc,pa):
    if o is None: return "Generate first.",None,None
    if not pa: return "Failed quality filter.",None,None
    eid=save_to_dataset(o,s,m,cat,sev,sc,pa)
    t,f=get_dataset_stats()
    return f"Saved: {eid}",t,f

def do_dl(): return download_mvtec_dataset()
def do_train_real(cat):
    global training_results; training_results.clear()
    m=train_patchcore(cat,run_name="Real Only")
    if "error" in m: return m["error"],None
    return "Done (Real Only):\n"+"\n".join(f"{k}:{v:.4f}" if isinstance(v,(int,float)) else f"{k}:{v}" for k,v in m.items()),generate_comparison_plot()
def do_train_aug(cat):
    c,msg=inject_synthetic_into_mvtec(cat)
    if c==0: return msg,None
    m=train_patchcore(cat,run_name="Real + Synthetic")
    if "error" in m: return m["error"],None
    return f"{msg}\n\nDone (Real+Synthetic):\n"+"\n".join(f"{k}:{v:.4f}" if isinstance(v,(int,float)) else f"{k}:{v}" for k,v in m.items()),generate_comparison_plot()

with gr.Blocks(title="DefectForge") as demo:
    so,ss,sm,ssc,sp=gr.State(None),gr.State(None),gr.State(None),gr.State(0.0),gr.State(False)
    gr.Markdown("# 🏭 DefectForge: End-to-End Diffusion Pipeline")
    gr.Markdown("Generate → Validate → Save → Train → Compare")
    with gr.Tabs():
        with gr.TabItem("🔬 Generate"):
            with gr.Row():
                with gr.Column(scale=1):
                    inp=gr.ImageEditor(label="Upload & Draw Mask",type="filepath",image_mode="RGB")
                    cd=gr.Dropdown(choices=["bottle","hazelnut","cable","capsule","carpet","grid","leather","metal_nut","pill","screw","tile","toothbrush","transistor","wood","zipper"],value="bottle",label="Category")
                    sr=gr.Radio(choices=["Low","Medium","High"],value="Medium",label="Severity")
                    gb=gr.Button("🚀 Generate",variant="primary")
                    st=gr.Textbox(label="Status")
                    sb=gr.Button("💾 Save",variant="secondary")
                    ss_box=gr.Textbox(label="Save Status")
                with gr.Column(scale=2):
                    with gr.Row(): oi=gr.Image(label="Synthetic Defect"); om=gr.Image(label="Mask")
                    with gr.Row(): oh=gr.Image(label="SSIM Heatmap"); qb=gr.Textbox(label="Filter")
            with gr.Row(): ai=gr.Image(label="Anomaly Heatmap"); at=gr.Textbox(label="Anomaly Report",lines=4)
            ap=gr.Plot(label="Report")
        with gr.TabItem("📊 Stats"):
            fp=gr.Plot(value=generate_pipeline_flowchart())
            rb=gr.Button("🔄 Refresh")
            stxt=gr.Textbox(label="Summary")
            splt=gr.Plot(label="Analytics")
        with gr.TabItem("🎯 Train Detector"):
            gr.Markdown("### Train PatchCore Anomaly Detector")
            gr.Markdown("**Step 1:** Download MVTec AD dataset")
            db=gr.Button("📥 Download MVTec AD",variant="secondary")
            ds=gr.Textbox(label="Download Status",lines=3)
            gr.Markdown("---\n**Step 2:** Train on real data only (baseline)")
            with gr.Row():
                tc=gr.Dropdown(choices=["bottle","hazelnut","cable","capsule","carpet","grid","leather","metal_nut","pill","screw","tile","toothbrush","transistor","wood","zipper"],value="bottle",label="Category")
                trb=gr.Button("🔵 Train Real Only",variant="primary")
            trl=gr.Textbox(label="Real Only Log",lines=6)
            gr.Markdown("---\n**Step 3:** Inject synthetic data & re-train")
            tab=gr.Button("🟢 Train Real + Synthetic",variant="primary")
            tal=gr.Textbox(label="Real+Synthetic Log",lines=6)
            gr.Markdown("---\n**Step 4:** Compare")
            cp=gr.Plot(label="Comparison")
        with gr.TabItem("📈 Reference"):
            rf,ra=plt.subplots(figsize=(8,5))
            bs=ra.bar(['Img AUROC','Img F1','Pxl AUROC','Pxl F1'],[.992,.933,.978,.803],color=['#1f77b4','#ff7f0e','#2ca02c','#d62728'])
            for b in bs: ra.text(b.get_x()+b.get_width()/2,b.get_height()+.02,f"{b.get_height():.3f}",ha='center')
            ra.set_ylim(0,1.1);ra.set_title("PatchCore Baseline");plt.tight_layout()
            gr.Plot(value=rf)
    gb.click(fn=generate_defect_flow,inputs=[inp,cd,sr],outputs=[om,oi,oh,qb,ai,at,ap,st,so,ss,sm,ssc,sp])
    sb.click(fn=save_gen,inputs=[so,ss,sm,cd,sr,ssc,sp],outputs=[ss_box,stxt,splt])
    rb.click(fn=lambda:get_dataset_stats()+(generate_pipeline_flowchart(),),outputs=[stxt,splt,fp])
    demo.load(fn=lambda:get_dataset_stats()+(generate_pipeline_flowchart(),),outputs=[stxt,splt,fp])
    db.click(fn=do_dl,outputs=[ds])
    trb.click(fn=do_train_real,inputs=[tc],outputs=[trl,cp])
    tab.click(fn=do_train_aug,inputs=[tc],outputs=[tal,cp])

demo.launch(share=True)
