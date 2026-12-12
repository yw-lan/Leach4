"""原始 Excel 逐段核查与 V2.5 机理分叉。运行 python -B results/field_study/run.py [工作簿路径]。"""
from pathlib import Path
import hashlib
import sys
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))
from config import make_v25_2d_config
from leach_plant import ZhuyeThreeTankPlant
from instrumentation import DualSpentAcidActuator, BypassPHSensor
from multi_rate_env import compute_observable_5min_reward_2d

SOURCE = Path(sys.argv[1]) if len(sys.argv)>1 else Path("E:/postgraduate/data/浸出数据.xlsx")
cfg = make_v25_2d_config()
cfg.instrument.ph_noise_sigma = 0.0
K = cfg.disturbance.v25_latent_scale
BASE = ZhuyeThreeTankPlant(cfg.plant)
U = BASE.nominal_inputs()
INITIAL = BASE.reset_to_inputs(U, jitter_std=0)
COLUMNS = ["pH","酸上清","1#废液","2#废液","混合液","1#焙砂","2#焙砂","3#焙砂","废酸总量","焙砂总量"]
# 仅用于标注这份工作簿上的可见现象，不给未知扰动贴标签。
TAGS = {
    2:"起始已越界，左端截断",
    131:"上清升高、混合液近零，随后 2# 废液近零",
    367:"1# 向 3# 移矿，总焙砂基本不变",
    848:"上清与废酸同升，后减酸时 pH 仍下降",
    1310:"总焙砂曾近零，废酸近零，上清仍有流量",
    1681:"废酸近零、低负荷，随后逐步恢复",
    1908:"低负荷恢复后轻微越上限",
    2477:"混合液降至近零，上清升高，随后减矿",
    2720:"恢复混合液后，废酸与上清上升",
    3157:"上清明显减少，初期总矿量变化小",
    3325:"2# 焙砂恢复后再次越上限",
    4386:"混合液先降至近零，越界后上清升高，后期 2# 废液近零",
    4799:"高上清，随后增矿、混合液近零",
    5841:"总矿量平稳，上清先升，越界后混合液短时近零",
    7970:"高负荷下持续轻微越上限",
}

def field():
    df = pd.read_excel(SOURCE, sheet_name="Sheet1")[COLUMNS]
    df.index = np.arange(len(df))+2
    df.index.name = "原表行号"
    p, s, f1, f2, mix, m1, m2, m3, a, m = df.to_numpy(float).T
    assert len(df)==8330 and np.isfinite(df.to_numpy(float)).all()
    distance = np.maximum(0.,np.maximum(3-p,p-3.5))
    low, high = p<3, p>3.5
    bad = low|high
    near = (m<1)|(a<1)
    state = high.astype(int)-low.astype(int)
    cuts = np.flatnonzero(np.r_[True, np.diff(state)!=0, True])
    rec=[]
    for i,j in zip(cuts[:-1],cuts[1:]):
        if not state[i]: continue
        e = i+np.argmax(distance[i:j])
        rec.append([i+2,j+1,"低" if low[i] else "高",j-i,e+2,p[e],distance[e],distance[i:j].sum(),
                    distance[i:j].sum()/distance.sum(),near[i:j].sum(),TAGS.get(i+2,"")])
    events=pd.DataFrame(rec,columns=["首行","末行","方向","记录数","首次极值行","极值 pH","最远偏离","累计偏离","偏离占比","近零行数","现场可见变化（含前后邻域）"])
    assert events["记录数"].sum()==bad.sum() and np.isclose(events["累计偏离"].sum(),distance.sum())
    assert set(events["首行"])==set(TAGS), "本脚本的事件标注仅适用于原始工作簿"
    # 不重用任何相邻区间内的增量。先固定网格，再在全部可能起点上做敏感性检查。
    detail, starts = [], []
    for h in [15,30,60]:
        for offset in range(h):
            eligible=selected=same=rechecked=same2=0
            for i in range(offset,len(df)-h,h):
                j=i+h
                if m[i:j+1].min()<25 or a[i:j+1].min()<20 or np.ptp(m[i:j+1])>=1.5: continue
                eligible+=1
                dp,da=p[j]-p[i],a[j]-a[i]
                branches = (f1[j]+f2[j])-(f1[i]+f2[i])
                if abs(dp)<=.05 or abs(da)<=3: continue
                selected+=1
                same+=int(dp*da>0)
                confirm = abs(branches)>3 and branches*da>0
                rechecked+=int(confirm)
                same2+=int(confirm and dp*da>0)
                if h==30 and not offset:
                    detail.append([i+2,j+2,dp,da,branches,s[j]-s[i],mix[j]-mix[i],np.ptp(m[i:j+1]),
                                   "同向" if dp*da>0 else "反向","是" if confirm else "否"])
            starts.append([h,offset,eligible,selected,same,same/selected if selected else None,
                           rechecked,same2,same2/rechecked if rechecked else None])
    windows=pd.DataFrame(detail,columns=["首行","末行","ΔpH","Δ废酸总量","Δ两支路和","Δ酸上清","Δ混合液","焙砂极差","变化方向","支路也确认"])
    sensitivity=pd.DataFrame(starts,columns=["间隔行数","起点偏移","满足负荷条件","两项明显变化","同向数","同向比例","支路确认数","确认后同向数","确认后同向比例"])
    summary=[
        ["输入文件",SOURCE.name],["SHA256",hashlib.sha256(SOURCE.read_bytes()).hexdigest()],
        ["行数",len(p)],["越界",bad.sum()],["低于 3.0",low.sum()],["高于 3.5",high.sum()],
        ["越界比例",bad.mean()],["低侧偏离占比",distance[low].sum()/distance.sum()],
        ["偏离最大的四段占比",events.nlargest(4,"累计偏离")["偏离占比"].sum()],
        ["近零记录",near.sum()],["近零中的越界",bad[near].sum()],["其余记录越界比例",bad[~near].mean()],
        ["相邻 pH 完全相同比例",np.mean(np.diff(p)==0)],
        ["废酸总量与分支和相差大于 2 的比例",np.mean(abs(a-f1-f2)>2)],
        ["行号口径","第 1 行为表头，原表无时间戳。保留重复行，按行计数。"],
        ["越界口径","[3.0, 3.5] 为合格。累计偏离按每行到最近合格边界的超限距离相加。"],
        ["近零口径","废酸总量或焙砂总量 < 1，仅标记特殊记录，无法据此认定停车。"],
        ["窗口口径","两端相隔 h 行。全段焙砂 ≥ 25、极差 < 1.5、废酸 ≥ 20。明显变化要求 |ΔpH| > 0.05 且 |Δ废酸| > 3。"],
        ["方向核验","总量列定义方向。若两支路和变化绝对值也 > 3 且与总量方向一致，列为支路确认。"],
        ["解释边界","总量和分支并非始终同步。流量记录不等于动作指令，同向统计不能当作因果效应。"],
        ["仿真设置","名义稳态，从第 1 至 10 分钟作余弦过渡。只启用指定扰动，保留阀动态、测量滞后，关闭噪声漂移。"],
        ["仿真动作","脉冲在第 6 至 10 分钟施加，随后恢复名义指令。总差按 65% 和 35% 分配。持续动作维持到终点。"],
        ["仿真回报","用测量 pH 和项目双阀奖励函数，从第 6 分钟起计算 36 步折扣回报，γ=0.97。越界按真实 pH 计。"],
        ["选择偏差","两批次各半，只比较减酸与保持。选择概率为专门构造的示例，未从现场或默认行为策略估计。"]
    ]
    return df,{"读我":pd.DataFrame(summary,columns=["指标或说明","结果与计算口径"]),"连续越界":events,"同向窗口":windows,"起点敏感性":sensitivity}

def command(delta):
    return np.array([U.fa1_m3h+.65*delta,U.fa2_m3h+.35*delta])

def simulate(case,delta,start,duration,n):
    # 所有分支共用同一份已收敛的物理状态和槽间缓冲。
    plant=deepcopy(BASE)
    valve=DualSpentAcidActuator(cfg.plant,cfg.instrument)
    sensor=BypassPHSensor(cfg.instrument)
    gen=np.random.default_rng(0)
    sensor.reset(gen,INITIAL["pH3_true"],enable_drift=False)
    cf,beta,csup={"C3":(20,-.030,9),"C4":(-20,.025,-8.5)}.get(case,(0,0,0))
    rows=[]
    for t in range(1,n+1):
        w=.5-.5*np.cos(np.pi*min(1.,(t-1)/9.))
        shift=10*w if case=="移矿" else 0.
        delta_t=delta if start<t<=start+duration else 0.
        u1,u2=command(delta_t)
        _,v1,v2=valve.step(u1,u2)
        u=replace(U,fa1_m3h=v1,fa2_m3h=v2,cf_gl=U.cf_gl+cf*K*w,
                  beta_sol=U.beta_sol+beta*K*w,csup_gl=U.csup_gl+csup*K*w,
                  fsup_m3h=U.fsup_m3h+100*w*(case=="上清增加"),
                  m1_th=U.m1_th-shift,m3_th=shift)
        snap=plant.step_one_minute(u)
        y=sensor.measure(gen,snap["pH3_true"],enable_drift=False)
        rows.append([t,snap["pH3_true"],y,snap["pH2_true"],u1,u2,v1,v2,u.fsup_m3h,u.fmix_m3h,u.m1_th,u.m2_th,u.m3_th,u.cf_gl,u.beta_sol,u.csup_gl])
    return pd.DataFrame(rows,columns=["分钟","真实pH","测量pH","二槽pH","指令1","指令2","流量1","流量2","上清","混合液","M1","M2","M3","Cf","β","Csup"])

def experiments():
    cases={}
    summary=[]
    for name,case,change,start in [("名义","C0",0,0),("等量移矿","移矿",0,0),("上清・不调","上清增加",0,0),
                                   ("上清・早调","上清增加",-14,10),("上清・晚调","上清增加",-14,90)]:
        r=cases[name]=simulate(case,change,start,180,180)
        p=r["真实pH"].to_numpy()
        summary.append([name,change,start,p.min(),p.max(),p[-1],int((abs(p-3.25)>.25).sum())])
    pulse=[]
    ret={}
    for c in ["C0","C3","C4"]:
        for d in [-12,0,12]:
            r=cases[f"{c}脉冲{d:+d}"]=simulate(c,d,5,5,185)
            y=r["测量pH"].to_numpy()
            rew=[]
            for i in range(36):
                start=5+5*i
                rew.append(compute_observable_5min_reward_2d(y[start:start+5],command(d if i==0 else 0),
                            command(d if i==1 else 0),U.m1_th,cfg.multi_rate))
            G=ret[c,d]=float(np.dot(rew,cfg.multi_rate.gamma**np.arange(36)))
            pulse.append([c,d,y[:5].mean(),r["二槽pH"].iloc[4],rew[0],G])
    obs=["测量pH","流量1","流量2","M1","M2","M3","上清","混合液"]
    for k,r in cases.items():
        if "脉冲" in k:
            np.testing.assert_allclose(r[obs].iloc[:5],cases["名义"][obs].iloc[:5],rtol=0,atol=1e-11)
    # 同一批次内的干预比较，与按人为设定的行为概率挑选动作后得到的分组比较。
    bias=[]
    for q in [.5,.6,.7,.8,.9]:
        gc=ret["C3",-12]*q+ret["C0",-12]*(1-q)
        gh=ret["C3",0]*(1-q)+ret["C0",0]*q
        gdo=(ret["C3",-12]+ret["C0",-12]-ret["C3",0]-ret["C0",0])/2
        bias.append([q,1-q,gc,gh,gc-gh,gdo])
    tables={
        "持续扰动":pd.DataFrame(summary,columns=["实验","总酸变化","调整前分钟","最低pH","最高pH","终点pH","越界分钟"]),
        "单步脉冲":pd.DataFrame(pulse,columns=["批次","脉冲幅度","前5分测量pH","第5分二槽pH","第一步奖励","3小时折扣回报"]),
        "选择偏差示例":pd.DataFrame(bias,columns=["C3减酸概率","C0减酸概率","减酸组回报","保持组回报","分组差","真实干预差"]),
        "仿真轨迹":pd.concat(cases,names=["实验","序号"]).reset_index().drop(columns="序号")}
    return cases,tables

def logged_signal():
    # 保留采集器的时点定义，决策时补偿对照该步末的化学计量需酸修正量。
    p=OUT.parents[1]/"datasets/v2_5_rho10_30ep/zhuye_v25_rho10_30ep_diagnostics.npz"
    if not p.exists():
        return {}
    rows=[]
    with np.load(p) as ar:
        age=ar["mins_since_switch_5m"]
        d=ar["delta_fa_star_5m"]
        u=ar["u_offlog_8d"][:,-1]
        for lo,hi in [(0,30),(30,60),(60,90),(90,120),(120,150),(150,9999)]:
            sel=(age>=lo)&(age<hi)
            rows.append([lo,hi-1 if hi<9999 else "下次切换前",int(sel.sum()),np.corrcoef(d[sel],u[sel])[0,1]])
    return {"已有ρ1日志":pd.DataFrame(rows,columns=["切换后起始分钟","终止分钟","5 分钟步数","决策时补偿与步末需酸修正相关系数"])}

NAVY="#182E46"
BLUE="#1769AD"
TEAL="#038274"
RED="#BE422F"
GOLD="#BA670B"
MUTED="#50687E"
def theme():
    mpl.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False,
        "figure.facecolor":"white","axes.spines.top":False,"axes.spines.right":False,
        "axes.spines.left":False,"axes.spines.bottom":False,"axes.labelcolor":MUTED,
        "text.color":NAVY,"xtick.color":MUTED,"ytick.color":MUTED,"xtick.major.size":0,
        "ytick.major.size":0,"xtick.major.pad":6,"ytick.major.pad":6,"font.size":11.5,
        "legend.frameon":False,"axes.axisbelow":True,"lines.linewidth":2.4,
        "axes.titlelocation":"left","axes.titleweight":"bold","axes.titlesize":13.5})
def setup(ax,title):
    ax.grid(axis="y",color="#DEE6EB",linewidth=.8)
    ax.set_title(title,pad=12)
    ax.margins(x=0)
    ax.tick_params(labelsize=10.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
def band(ax,lower=2.15,upper=3.73):
    ax.axhspan(3,3.5,color="#E0F3EC",lw=0,zorder=-2)
    ax.set_ylim(lower,upper)
    ax.set_yticks([v for v in [2.25,2.5,2.75,3.,3.25,3.5,3.75] if lower<=v<=upper])
def label(ax,x,y,t,color,dx=0,dy=12):
    ax.annotate(t,(x,y),xytext=(dx,dy),textcoords="offset points",ha="center",va="center",
                color=color,fontsize=10.5,fontweight="bold")
def field_plot(df):
    fig=plt.figure(figsize=(13.6,8.35))
    fig.text(.073,.941,"现场实测   |   同样偏低的 pH，可能处在相反的变化阶段",weight="bold",fontsize=20)
    fig.text(.074,.9,"横轴为 Excel 行号。浅绿色为合格区间，两个标记分别取下降段与恢复段，流量沿用原表数值。",color=MUTED)
    grid=fig.add_gridspec(3,1,left=.076,right=.967,top=.823,bottom=.092,hspace=.62,height_ratios=[1.04,1.12,.87])
    ax,b,c=[fig.add_subplot(grid[j]) for j in range(3)]
    setup(ax,"01    全部 8,330 条记录中的 15 段越界")
    band(ax,2.,3.79)
    x=df.index.to_numpy()
    y=df["pH"].to_numpy()
    ax.plot(x,y,color=NAVY,lw=1.65)
    for mask,col in [(y<3,RED),(y>3.5,BLUE)]:
        ax.plot(x,np.where(mask,y,np.nan),color=col,lw=2.)
    ax.set_ylabel("pH")
    ax.set_yticks([2.,2.5,3.,3.5])
    ax.set_xticks([2,1000,2000,3000,4000,5000,6000,7000,8000])
    ax.axvspan(718,1080,fc=GOLD,alpha=.14)
    label(ax,895,2.08,"下图放大",GOLD,0,0)
    label(ax,1415,2.14,"废酸近零",RED,50,5)
    label(ax,4578,2.256,"2.256",RED,0,-10)
    label(ax,6019,2.585,"2.585",RED,0,-12)
    q=df.loc[715:1085]
    setup(b,"02    第 715–1085 行    /    pH 跌破下限后逐步恢复")
    band(b,2.11,3.72)
    b.set_yticks([2.25,2.5,3.,3.5])
    b.plot(q.index,q["pH"],color=NAVY)
    b.set_ylabel("pH")
    b.scatter([872,1010],df.loc[[872,1010],"pH"],color=[RED,TEAL],s=54,zorder=4)
    label(b,872,df.loc[872,"pH"],"872 行    2.668",RED,50,14)
    label(b,1010,df.loc[1010,"pH"],"1010 行    2.680",TEAL,-52,14)
    label(b,782,3.51,"读数保持",MUTED,0,7)
    setup(c,"03    同一段内的废酸总量    /    后续 30 行分别减少 32.08、增加 12.20")
    c.plot(q.index,q["废酸总量"],color=BLUE)
    c.set_ylim(65,135)
    c.set_ylabel("废酸总量")
    c.set_xlabel("原表行号")
    for j,col in [(872,RED),(1010,TEAL)]:
        for ax1 in [b,c]:
            ax1.axvspan(j,j+30,facecolor=col,alpha=.075)
            ax1.axvline(j,color=col,ls=":",lw=1.2)
        c.scatter([j,j+30],df.loc[[j,j+30],"废酸总量"],color=col,zorder=3,s=35)
        c.plot(df.loc[j:j+30].index,df.loc[j:j+30,"废酸总量"],color=col)
    label(c,902,88.95,"−32.08",RED,-20,-15)
    label(c,1040,104.59,"+12.20",TEAL,-8,14)
    fig.savefig(OUT/"field.png",dpi=170)
    plt.close(fig)

def sim_plot(cases,tables):
    fig=plt.figure(figsize=(13.6,8.1))
    fig.text(.073,.94,"V2.5 对照实验   |   扰动、调整时机与动作价值",weight="bold",fontsize=20)
    fig.text(.074,.897,"从同一名义稳态分支。上排只改可见进料和校正时机，下排只改隐藏成分和一次 5 分钟指令。",color=MUTED)
    grid=fig.add_gridspec(2,2,left=.075,right=.955,top=.797,bottom=.14,wspace=.23,hspace=.62)
    a,b,c,d=[fig.add_subplot(g) for g in grid]
    setup(a,"01    焙砂总量不变，10 t/h 从 1 号槽转至 3 号槽")
    setup(b,"02    上清增加 100 m³/h，同样减酸 14 m³/h")
    for ax in [a,b]:
        band(ax,2.53,3.765)
        ax.set_xticks(range(0,181,30))
        ax.set_xlabel("仿真时间（分钟）")
    for ax,names in [(a,[("名义","无扰动",MUTED,"--"),("等量移矿","移矿",BLUE,"-")]),
                     (b,[("上清・早调","第 10 分钟后调整",TEAL,"-"),("上清・晚调","第 90 分钟后调整",RED,"-"),("上清・不调","不调",MUTED,"--")])]:
        ax.set_ylabel("真实 pH")
        for key,name,col,ls in names:
            r=cases[key]
            ax.plot([0]+list(r["分钟"]),[INITIAL["pH3_true"]]+list(r["真实pH"]),ls=ls,color=col,lw=2.2,label=name)
        ax.legend(loc="lower left" if ax==a else "upper left",ncol=len(names),fontsize=9.7,columnspacing=1.3,handlelength=1.6)
    for ax,kind in [(c,"C3"),(d,"C4")]:
        setup(ax, ("03    过酸倾向 C3" if ax==c else "04    欠酸倾向 C4")+"    /    相对保持动作的折扣回报差")
        sub=tables["单步脉冲"]
        g=sub.loc[sub["批次"]==kind,"3小时折扣回报"].to_numpy()
        val=g-g[1]
        ax.set_ylim(-1.55,1.55)
        ax.set_yticks([-1.2,-.6,0,.6,1.2])
        ax.axhline(0,lw=.9,color=MUTED)
        ax.bar([0,1,2],val,color=[TEAL if v>0 else RED for v in val],width=.44)
        ax.set_xlim(-.62,2.62)
        ax.set_xticks([0,1,2],["减酸 12","保持","加酸 12"])
        ax.set_xlabel("总废酸指令变化（m³/h）")
        for j,v in enumerate(val):
            label(ax,j,v,f"{v:+.2f}" if v else "0",NAVY,0,-13 if v<0 else 12)
    fig.text(.073,.034,"下排在第 6–10 分钟改变指令，此后恢复名义指令。按项目测量奖励累加 3 小时，折扣系数 0.97。",color=MUTED,fontsize=10.5)
    fig.savefig(OUT/"simulation.png",dpi=170)
    plt.close(fig)

def save_book(tables):
    with pd.ExcelWriter(OUT/"evidence.xlsx",engine="xlsxwriter") as xw:
        book=xw.book
        head=book.add_format({"font_name":"Microsoft YaHei","font_size":10,"font_color":"white","bg_color":NAVY,"bold":True,"valign":"vcenter"})
        fmt={}
        for typ,num in [("text","General"),("real","0.0000"),("pct","0.00%"),("int","0")]:
            fmt[typ]=book.add_format({"font_name":"Microsoft YaHei","font_size":10,"num_format":num,"valign":"vcenter","text_wrap":typ=="text"})
        for name,tab in tables.items():
            ws=book.add_worksheet(name)
            ws.freeze_panes(1,1)
            ws.hide_gridlines(2)
            ws.set_tab_color(TEAL if name in ["读我","连续越界","同向窗口","起点敏感性","原表索引"] else BLUE)
            ws.set_row(0,30)
            ws.set_default_row(22)
            for j,col in enumerate(tab.columns):
                width=max(14,len(str(col))*2+4)
                if name=="读我":width=[38,104][j]
                if col=="现场可见变化（含前后邻域）":width=63
                if col=="实验":width=21
                ws.set_column(j,j,width)
                ws.write(0,j,col,head)
            for i,row in enumerate(tab.itertuples(index=False,name=None),1):
                if name=="读我": ws.set_row(i,40 if i>13 else 26)
                for j,x in enumerate(row):
                    col=tab.columns[j]
                    if pd.isna(x): continue
                    typ="text" if isinstance(x,str) else "int" if isinstance(x,(int,np.integer)) else "real"
                    if typ!="text" and ("比例" in col or "占比" in col or "概率" in col or (name=="读我" and ("比例" in row[0] or "占比" in row[0]))):typ="pct"
                    ws.write(i,j,x,fmt[typ])
            if name!="读我": ws.autofilter(0,0,len(tab),len(tab.columns)-1)

if __name__=="__main__":
    theme()
    df,raw=field()
    cases,sims=experiments()
    field_plot(df)
    sim_plot(cases,sims)
    tabs={**raw,**sims,**logged_signal(),"原表索引":df.reset_index()}
    save_book(tabs)
    print({k:len(v) for k,v in tabs.items()})
    print(raw["读我"].iloc[2:14].to_string(index=False))
    print(sims["持续扰动"].to_string(index=False))
    print(sims["单步脉冲"].to_string(index=False))
    print(sims["选择偏差示例"].to_string(index=False))
    if "已有ρ1日志" in tabs:print(tabs["已有ρ1日志"].to_string(index=False))
