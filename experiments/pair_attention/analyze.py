"""Export figures and tables for all layer and next-token measurements."""
import argparse
import base64
import csv
from collections import defaultdict
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


LABEL={"pair":"Scores from cached Q/K","oracle":"True block weights","no_examples":"Omit all examples"}
COLOR={"pair":"#a94723","oracle":"#146b83","no_examples":"#565b60"}


def load(p):
    with p.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))


def save(p,rows):
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def values(rows,key):
    return np.asarray([float(r[key]) for r in rows])


def group(rows,keys):
    parts=defaultdict(list)
    for r in rows:parts[tuple(r[k] for k in keys)].append(r)
    return parts


def table(cols,rows):
    def line(tag,row):return "<tr>"+"".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in row)+"</tr>"
    return "<table>"+line("th",cols)+"".join(line("td",row) for row in rows)+"</table>"


def embed(p,alt):
    return f'<img alt="{escape(alt)}" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}">'


def analyze(root):
    summaries=[];layers=[];per_probe=[];checks={}
    for layout in ("bare","anchored"):
        for path in ("reference","greedy"):
            d=root/(layout+"-"+path)
            run=json.loads((d/"run.json").read_text())
            assert (run["triples"],run["layers"],run["probes"])==(120,28,4)
            tokens=load(d/"tokens.csv")
            checks[d.name]=run["native_reference_max_tv"]
            for (mode,),rs in group(tokens,["mode"]).items():
                p=values(rs,"tv")
                dif=values(rs,"exact_top1")!=values(rs,"approx_top1")
                assert ((p>=0)&(p<=1.00001)).all()
                cohorts=group(rs,["triple","probe"])
                assert len(cohorts)==480
                all_match=sum(all(r["exact_top1"]==r["approx_top1"] for r in case) for case in cohorts.values())
                first=[r for r in rs if r["sql_token"]=="1"]
                native_diff=sum(r["target"]!=r["exact_top1"] for r in rs) if path=="greedy" else 0
                # Also count exact reproduction of the *generated* reference, allowing for numerical ties.
                target_match=sum(all(r["target"]==r["approx_top1"] for r in case) for case in cohorts.values()) if path=="greedy" else ""
                summaries.append(dict(layout=layout,trajectory=path,mode=mode,positions=len(rs),
                    tv_mean=p.mean(),tv_median=np.median(p),tv_p95=np.quantile(p,.95),
                    js_bits_mean=values(rs,"js_bits").mean(),kl_nats_mean=values(rs,"kl_nats").mean(),
                    top1_changes=int(dif.sum()),top1_agreement=1-dif.mean(),
                    mean_common_top5=values(rs,"top5_overlap").mean(),first_token_tv=values(first,"tv").mean(),
                    entire_path_top1_matches=all_match,greedy_reference_top1_mismatches=native_diff,
                    entire_native_greedy_path_matches=target_match))
                for (probe,),rr in group(rs,["probe"]).items():
                    per_probe.append(dict(layout=layout,trajectory=path,mode=mode,probe=probe,
                        positions=len(rr),mean_tv=values(rr,"tv").mean(),
                        top1_agreement=(values(rr,"exact_top1")==values(rr,"approx_top1")).mean()))
            if path=="reference":
                m=load(d/"layers.csv")
                for (layer,demo,mode),rs in group(m,["layer","demo","mode"]).items():
                    assert len(rs)==120
                    layers.append(dict(layout=layout,demo=int(demo),layer=int(layer),mode=mode,
                        attention_tv=values(rs,"attention_tv").mean(),
                        relative_frobenius=values(rs,"relative_frobenius").mean(),
                        relative_output_l2=values(rs,"relative_output_l2").mean()))
    save(root/"distribution_summary.csv",summaries);save(root/"layer_summary.csv",layers)
    save(root/"per_probe.csv",per_probe)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    for ax,key,title in zip(axes,["attention_tv","relative_output_l2"],["Attention weights · total variation","Attention output · relative L2 error"]):
        for layout,ls in [("bare","-"),("anchored","--")]:
            for mode in ("pair","oracle"):
                rr=sorted((r for r in layers if r["layout"]==layout and r["demo"]==3 and r["mode"]==mode),key=lambda x:x["layer"])
                ax.plot([r["layer"] for r in rr],[r[key] for r in rr],ls,color=COLOR[mode],
                        label=LABEL[mode]+(" (S in pairs)" if layout=="anchored" else ""))
        ax.set(xlabel="Transformer layer",title=title,xlim=(1,28),ylim=(0,None));ax.grid(axis="y",alpha=.22)
    axes[0].legend(fontsize=8);fig.savefig(root/"layer_errors.png",dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    for ax,path in zip(axes,["reference","greedy"]):
        rr=[r for r in summaries if r["trajectory"]==path]
        xs=np.arange(3)
        for offset,layout in [(-.19,"bare"),(.19,"anchored")]:
            vs=[next(r["tv_mean"] for r in rr if r["layout"]==layout and r["mode"]==mode) for mode in LABEL]
            ax.bar(xs+offset,vs,width=.36,label="S in cross-pairs" if layout=="anchored" else "Bare cross-pairs",
                   color="#277b8b" if layout=="anchored" else "#bd6743")
        ax.set(xticks=xs,xticklabels=["Cached weights","True weights","No examples"],ylabel="Mean next-token TV",
               title="SQL reference history" if path=="reference" else "Full model’s greedy history");ax.grid(axis="y",alpha=.2)
    axes[0].legend(fontsize=8);fig.savefig(root/"token_distributions.png",dpi=170);plt.close(fig)
    mats=np.load(root/"bare-reference/example_matrices.npz")
    with PdfPages(root/"attention_matrices.pdf") as pdf:
        for layer in range(1,29):
            arr=mats[f"layer_{layer}"];assert np.max(np.abs(arr.sum(-1)-1))<1e-4
            fig,ax=plt.subplots(2,2,figsize=(11,6),layout="constrained")
            for j,title in enumerate(["Full prompt","Pairwise reconstruction","Pairwise with true block weights","Absolute error of pairwise reconstruction"]):
                axis=ax.flat[j];image=arr[j] if j<3 else abs(arr[1]-arr[0])
                hm=axis.imshow(image,aspect="auto",interpolation="nearest",vmin=0,vmax=1,cmap="magma")
                axis.set(title=title,xlabel="Key position in S + A + B + C",ylabel="Query within C")
            fig.colorbar(hm,ax=ax.ravel().tolist(),shrink=.8)
            fig.suptitle(f"Attention on example C · layer {layer} · query head 0")
            pdf.savefig(fig)
            if layer==16:fig.savefig(root/"layer16_matrices.png",dpi=145)
            plt.close(fig)
    def fmt(x):return f"{x:.4f}"
    def pct(x):return f"{100*x:.1f}%"
    disttable=table(["Pair context","Token history","Method","Mean TV","p95 TV","Mean JS (bits)","Top-1 agreement","Whole path¹"],
        [(r["layout"],r["trajectory"],LABEL[r["mode"]],fmt(r["tv_mean"]),fmt(r["tv_p95"]),fmt(r["js_bits_mean"]),
          pct(r["top1_agreement"]),f'{r["entire_path_top1_matches"]}/480') for r in summaries])
    ref={r["layout"]:r for r in summaries if r["trajectory"]=="reference" and r["mode"]=="pair"}
    generated={r["layout"]:r for r in summaries if r["trajectory"]=="greedy" and r["mode"]=="pair"}
    layertable=table(["Layer","Pair TV","Oracle TV","Pair relative matrix error","Oracle relative matrix error",
                      "Pair output error","Oracle output error"],
        [[i]+[fmt(next(r[k] for r in layers if r["layout"]=="bare" and r["demo"]==3 and r["layer"]==i and r["mode"]==m))
               for k in ("attention_tv","relative_frobenius","relative_output_l2") for m in ("pair","oracle")] for i in range(1,29)])
    text=f"""<!doctype html><meta charset="utf-8"><title>Pairwise attention on Qwen3</title>
    <style>body{{font:16px/1.5 system-ui;max-width:1040px;margin:3em auto;padding:0 20px;color:#203646}}
    h1,h2{{line-height:1.2}}table{{border-collapse:collapse;font-size:14px}}th,td{{padding:.35em .65em;border-bottom:1px solid #cbd5da;text-align:right}}
    img{{max-width:100%}}th{{background:#ebf1f3}}section{{overflow-x:auto}}</style><h1>Reconstructing few-shot attention from pairs</h1>
    <p><b>Original implementation.</b> Each run cached pair-conditioned projections. It formed and normalized attention
    scores after adjusting queries and keys to the actual triple's token positions. A single fixed matrix per pair uses
    different relative positions whenever another segment intervenes.</p>
    <p>Qwen3-0.6B, FP32, 28 layers, RTX 5060 Laptop GPU. Ten fixed SQL examples, all 120 ordered-by-ID triples and four held-out SQL questions per triple.
    All results compare against full causal attention on the same prompt. Each head and query token has its own block weights.</p>
    <p><b>The first layer reconstructs to numerical precision, while errors accumulate in the deeper layers.</b>
    With literal example pairs, the mean next-token TV on authored SQL was {ref["bare"]["tv_mean"]:.3f}. Prepending the system prompt to each cross-pair reduced it to
    {ref["anchored"]["tv_mean"]:.3f}. Along the exact model’s greedy histories, {generated["bare"]["entire_native_greedy_path_matches"]}/480 bare-pair cases and
    {generated["anchored"]["entire_native_greedy_path_matches"]}/480 system-anchored cases reproduced the entire native greedy continuation through EOS or the 32-token cap.</p>
    <h2>Layerwise differences</h2>{embed(root/'layer_errors.png','Errors by transformer layer')}
    <p>Curves describe queries in the third demonstration, attending to the system, both previous examples and the causal part of themselves.
    Attention TV is half the sum of absolute probability differences in a row, averaged over heads and tokens and then equally over triples.
    Relative Frobenius error is the norm of the matrix difference divided by the exact norm. Relative output error measures the same ratio for the attention-weighted value vectors before output projection.
    The CSV also contains results for the second example. S and the first example are processed exactly.</p>
    <h2>Next-token distributions</h2>{embed(root/'token_distributions.png','Next-token distribution shifts under alternate histories')}
    <section>{disttable}</section><p>¹ Number of question/triple pairs for which every tested next-token argmax matched.
    Reference histories use the authored SQL tokens. Greedy histories use the exact model’s own tokens, up to EOS or 32 tokens.
    At every tested position both methods see identical text so differences measure the distributions conditional on the same history.
    A first disagreement on a greedy path implies divergence if each system generates independently. CSVs also report agreement against the actual native-generated token to expose numerical ties.
    The 480 prompts reuse four questions, so these comparisons describe this fixed bank and do not estimate population SQL accuracy.</p>
    <h2>How the intervention works</h2><p>For each example x, S+x supplies its query-to-system and causal self blocks. For example j preceding x,
    the bare version uses j+x for its cross block. The anchored version uses S+j+x. The projected Q and K from each cached run receive RoPE at their actual locations in the triple.
    The pair variant assembles scored blocks and softmaxes across all visible keys. The oracle preserves the same within-block probabilities and pairwise values but replaces each block’s
    total mass by the exact full model’s mass for that head, query token and layer. Both propagate the reconstructed outputs through the real residual and MLP layers.
    The held-out question uses ordinary attention to the resulting prefix states. The no-example control runs the same system, question and continuation without demonstrations.
    Block scores are materialized for measurement. This implementation tests fidelity and does not benchmark a serving speedup.</p>
    <p>The independent Hugging Face eager-attention check on all four branches of the first triple gave a maximum next-token TV of {max(checks.values()):.2g} compared with the instrumented exact forward pass.
    The numerical floor can depend on kernel shapes. Attention inputs use real, unquantized FP32 computation on the downloaded checkpoint.</p>
    <h2>Example attention matrices</h2>{embed(root/'layer16_matrices.png','Four matrix panels at layer 16')}
    <p>See <a href="attention_matrices.pdf">the 28-layer matrix atlas</a> for head 0 of triple ABC. Raw matrices for every illustrated layer are in the corresponding example_matrices.npz file.</p>
    <h2>All layers for bare pairs on the third example</h2><section>{layertable}</section>"""
    (root/"report.html").write_text(text,encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    analyze(p.parse_args().root)
