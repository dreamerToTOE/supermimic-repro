// Builds entirely from the pinned experiment history plus the unmodified R0 frame.
import fs from "node:fs/promises";
import path from "node:path";
import os from "node:os";
import { execFileSync as run } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createHash } from "node:crypto";

const src = path.dirname(fileURLToPath(import.meta.url));
const rt = process.env.RUNTIME || path.join(os.homedir(), ".cache/codex-runtimes/codex-primary-runtime/dependencies");
const tools = path.join(process.env.SKILL_DIR, "container_tools");
const py = process.env.RUNTIME_PYTHON || path.join(rt, "python/bin/python3");
const {Presentation, PresentationFile} = await import(pathToFileURL(path.join(rt,"node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs")));
const {defineLayoutSlot, fillLayoutSlot, addSlideNumber} = await import(pathToFileURL(path.join(tools,"native_layout_slots.mjs")));
const {makeSpeakerNotesParagraphs, applyPresentationChartFont, finalizePresentation} = await import(pathToFileURL(path.join(tools,"artifact_tool_utils.mjs")));
const workspaceDir = path.resolve(process.argv[2]);
const stage = path.join(workspaceDir, ".codex-finalizer");
const out = path.join(workspaceDir, "out");
await fs.mkdir(stage, {recursive:true});
await fs.mkdir(out, {recursive:true});
const data = JSON.parse(run(py, [path.join(src,"evidence.py")], {encoding:"utf8"}));
const photo = await fs.readFile(path.join(src,"assets/r0-jump.png"));
if (createHash("sha256").update(photo).digest("hex") !== "b5fd910d7e6bb1f3c6949bbdaf964946a9186bc05e002b4b585908f895fd2637") throw Error("R0 screenshot mismatch");

const font = "Noto Sans CJK SC";
const ink="#102E43", slate="#38546A", muted="#4E6778", jade="#007B71", blue="#2F66B3", rust="#C25D2A", white="#FFFFFF";
const neutral="#EFF4F8", sea="#DDF3F0", grid="#CFDCE4";
const pres = Presentation.create({slideSize:{width:1280,height:720}});
pres.theme.defaultFont = font;
const box=(left,top,width,height)=>({left,top,width,height});
const stroke=(fill,width=1)=>({style:"solid",fill,width});
const noLine=stroke("none",0);
const style=(pt,color=ink,bold=false,alignment="left",verticalAlignment="middle")=>({
  typeface:font,fontSize:pt+"pt",color,bold,alignment,verticalAlignment,wrap:"none",autoFit:"none",insets:0
});
const master=pres.masters.add("SuperMimic");
const layout=pres.layouts.add("中文技术汇报");
layout.setParentLayoutId(master.id);
const slots=[
  ["Title","title",box(50,22,1182,64),style(29,ink,true)],
  ["Subtitle","subtitle",box(52,93,1180,42),style(15.5,slate)],
  ["Footnote","body",box(52,668,1140,32),style(10.5,muted)]
].map(([name,type,position,style],index)=>defineLayoutSlot(layout,{name,type,index,position,style}));
addSlideNumber(master,{position:box(1198,668,32,32),style:style(11,muted,true,"right")});
function page(title,subtitle,footer) {
  const s=pres.slides.add({layoutId:layout.id,background:{fill:white}});
  [title,subtitle,footer].forEach((value,i)=>fillLayoutSlot(s,slots[i],value));
  return s;
}
function text(s,name,xy,value,pt=15,color=slate,bold=false,align="left"){
  const sh=s.shapes.add({name,geometry:"textbox",position:box(...xy),fill:"none",line:noLine});
  sh.text=value;
  sh.text.style=style(pt,color,bold,align);
  return sh;
}
const heading=(s,xy,title)=>text(s,"Panel heading",xy,title,17,ink,true);
function notes(s,cues,sources) {
  s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources});
}
function block(s,name,xy,main,sub,fill,fg,subcolor){
  const obj=s.shapes.add({name,geometry:"rect",position:box(...xy),fill,line:noLine});
  obj.text.style=style(14,fg,false,"center");
  obj.text=[{runs:[{run:main,style:{typeface:font,fontSize:"16pt",bold:true,color:fg}}],spaceAfter:400},
            {runs:[{run:sub,style:{typeface:font,fontSize:"12.5pt",color:subcolor}}]}];
  return obj;
}
function connect(s,a,b,fromSide,toSide,color=jade){
  return s.shapes.connect(a,b,{kind:"straight",fromSide,toSide,line:stroke(color,2.75),
    tail:{type:"triangle",width:"med",length:"med"}});
}
const chartStyle=(p,color=slate,bold=false)=>({typeface:font,fontSize:p+"pt",fill:color,bold});
function plot(s,xy,categories,series,isLog=false){
  const obj=s.charts.add("line",{
    position:box(...xy),categories,series,hasLegend:!isLog,
    chartLine:noLine,chartFill:white,plotAreaLine:noLine,plotAreaFill:white,
    legend:{position:"bottom",overlay:false,textStyle:chartStyle(11.5,ink)},
    xAxis:{position:"bottom",visible:true,tickLabelPosition:"low",line:stroke(grid,1),
      majorGridlines:null,minorGridlines:null,textStyle:chartStyle(12)},
    yAxis:{position:"left",min:isLog?0.01:0,max:isLog?10:1,...(isLog?{}:{majorUnit:0.2}),
      numberFormatCode:isLog?"General":"0.0",line:noLine,majorGridlines:stroke(grid,1),minorGridlines:null,
      visible:true,tickLabelPosition:"low",textStyle:chartStyle(11.5)},
    lineOptions:{smooth:false,grouping:"standard"},
    ...(isLog?{dataLabels:{visible:true,showValue:true,position:"top",numberFormatCode:"0.0000",
      numberFormatSourceLinked:false,textStyle:chartStyle(13,jade,true)}}:{})
  });
  applyPresentationChartFont(obj,{fontFamily:font});
  return obj;
}
function series(name,values,color,marker,width=3.7){
  return {name,values,fill:color,smooth:false,line:stroke(color,width),
    marker:{symbol:marker,size:8,fill:color,line:stroke(color,1)}};
}
function table(s,xy,widths,heights,values,which){
  const obj=s.tables.add({left:xy[0],top:xy[1],width:widths.reduce((a,b)=>a+b),
    height:heights.reduce((a,b)=>a+b),rows:values.length,columns:widths.length,values,columnWidths:widths});
  obj.styleOptions={headerRow:false,bandedRows:false,firstColumn:false,bandedColumns:false};
  obj.borders.assign(stroke(white,1.8));
  values.forEach((row,i)=>{
    obj.rows[i].height=heights[i];
    row.forEach((_,j)=>{
      const cell=obj.getCell(i,j), emphasis=which==="online"?i===3:j===3;
      const fg=i===0?white:emphasis?jade:ink;
      cell.fill=i===0?ink:emphasis?sea:i%2?"#F0F5F8":"#F7F9FB";
      cell.margins={left:j===0?11:3,right:j===0?3:3,top:2,bottom:2};
      cell.anchor="center";
      cell.text.style=style(i===0?12.5:(j===0&&which==="online"?12.5:14.5),fg,i===0||emphasis,j===0?"left":"center");
    });
  });
  return obj;
}

// 1. The six boxes carry the process text themselves. The return arrow closes the loop.
{
  const s=page("SuperMimic 用可微世界模型训练 G1 全身跟踪策略",
    "PPO 需要大量物理交互，反复求解接触与动力学的成本高。SuperMimic 用在线世界模型（WM）生成短轨迹来更新策略",
    "数据来源为 SuperMimic R0 训练归档与 R1 实验报告。R0 使用 RTX 4080，R1 的训练对照统一使用 RTX 4090。");
  heading(s,[52,148,455,40],"R1 在线训练闭环");
  text(s,"R1 硬件与环境",[411,149,383,38],"RTX 4090，256 个物理并行环境",13,muted,false,"right");
  const a=block(s,"物理采集",[52,205,217,100],"物理仿真采集","G1 执行当前策略",neutral,ink,slate);
  const b=block(s,"经验回放池",[315,205,217,100],"经验回放池","保存并复用状态转移",neutral,ink,slate);
  const c=block(s,"世界模型监督学习",[578,205,217,100],"监督训练世界模型","用 8 帧监督 7 步转移",neutral,ink,slate);
  const d=block(s,"可微展开",[578,405,217,100],"Actor 与 WM 推演","4,096 条想象轨迹各 32 步",sea,jade,slate);
  const e=block(s,"价值估计",[315,405,217,100],"Critic 估计末端价值","补足 32 步之后的回报",sea,jade,slate);
  const f=block(s,"策略梯度更新",[52,405,217,100],"BPTT 更新 Actor","梯度沿预测轨迹反传",jade,white,white);
  connect(s,a,b,"right","left",slate); connect(s,b,c,"right","left",slate);
  connect(s,c,d,"bottom","top"); connect(s,d,e,"left","right"); connect(s,e,f,"left","right");
  connect(s,f,a,"top","bottom");
  connect(s,b,d,"bottom","top","#628F99");
  text(s,"重新采集",[178,332,204,41],"用新策略再次采集",13.5,jade,true);
  text(s,"回放池采样",[371,355,150,36],"抽取起点",12.5,muted,false,"right");
  text(s,"模型权重锁定",[696,336,121,36],"固定权重",12.5,muted);
  heading(s,[842,148,390,40],"R0 跳跃动作回放");
  s.images.add({blob:photo,contentType:"image/png",alt:"R0 真实仿真帧。左侧是 jumps1_subject5 参考动作，右侧是 G1 闭环策略的物理回放。",
    position:box(842,205,386,149.38),fit:"cover",crop:{left:25/1280,right:25/1280,top:134/720,bottom:110/720}});
  text(s,"图注",[842,361,388,31],"左为参考动作，右为种子 0 的策略仿真",12.5,slate);
  text(s,"机器人与动作库",[842,404,390,32],"Unitree G1 有 29 个执行关节。",13,ink,true);
  text(s,"R0 长预算训练",[842,440,395,32],"种子 1 在 LAFAN1 的 40 条参考动作中",13,slate);
  text(s,"R0 长预算评估",[842,474,395,32],"完整跟踪 37 条，平均回报为 0.797678。",13,slate);
  heading(s,[52,548,362,40],"物理样本利用效率");
  heading(s,[454,548,380,40],"GPU 前向计算效率");
  heading(s,[852,548,377,40],"策略优化效率");
  text(s,"样本效率",[52,596,382,40],"相同物理步数下的归一化回报",14.5,slate);
  text(s,"前向计算效率",[454,596,385,40],"相同批量下每秒推演的控制步数",14.5,slate);
  text(s,"策略优化效率",[852,596,377,40],"固定模型下的更新耗时与回报变化",14.5,slate);
  notes(s,[
    "我先在 R0 跑通采集、训练、保存和独立物理评估。右图是首轮 seed 0 的跳跃片段。另一次长预算训练在 61,440,256 步达到 0.797678，完整跟踪 37/40。",
    "回放池有两个用途。一条路径用短序列监督世界模型，另一条路径提供 4,096 个想象起点。Actor 在模型里连续决策 32 步，Critic 估计末端以后的价值。",
    "更新 Actor 时暂时固定世界模型参数，但保留状态对动作的导数。BPTT 将后续奖励和末端价值的梯度传回较早的动作。更新后的策略返回仿真器，下一批数据再用于拟合模型。",
    "R1 分别测量物理样本利用效率、GPU 前向吞吐和策略优化效率。只有独立物理回放才能检验策略是否能完成目标动作。"
  ],["R0 训练与评估见 archive/training/README.md、config-audit.md 和 eval-protocol.md。",
     "R0 图像来自 jumps1_subject5 的参考帧 167，seed 0，step-040000。原始截图随本汇报保存在 assets/r0-jump.png。",
     "R1 采用结果版本 d197204。训练流程见 comparison/results/S0/report.md 及 S5/LEARNING_HANDOFF.md 第 2 节。"]);
}

// 2. A native line chart and an editable PowerPoint table have separate budget axes.
{
  const s=page("训练两小时后，SuperMimic 完整跟踪率达 91.67%",
    "三组共用一张 RTX 4090 和 256 个物理环境。每组用 3 个随机种子训练，再用 CPU 物理仿真独立评估全部 40 条动作",
    "数据来源为 R1 三种子全库评估与前向基准。回报按完整参考长度归一化后逐动作等权平均，完整跟踪率按两小时末点的 120 次评估计算。");
  const names=["PPO-Sim","PPO-WM-online","SuperMimic-online"];
  heading(s,[52,150,550,38],"归一化回报随训练时间的变化");
  heading(s,[633,150,601,38],"分别按物理步数和训练时间对照");
  plot(s,[44,202,548,311],["20 分钟","40 分钟","60 分钟","80 分钟","100 分钟","120 分钟"],
    data.online.map((m,i)=>series(names[i],m.wall,[rust,blue,jade][i],["triangle","square","circle"][i],i===2?4.7:3.5)));
  table(s,[633,207],[196,145,123,133],[53,55,55,55],
    [["算法","3,072 万步回报","两小时回报","完整跟踪率"],...data.online.map(({physical,wall,complete},i)=>
      [names[i],physical.toFixed(4),wall[5].toFixed(4),(100*complete/120).toFixed(2)+"%"])],"online");
  text(s,"自研对照",[634,438,601,35],"两组 PPO 均为自建对照，分别用物理仿真和在线 WM 采样。",13,slate);
  text(s,"官方实现",[634,473,600,35],"官方 SuperMimic 在 WM 中推演 32 步，通过 BPTT 更新策略。",13,slate);
  text(s,"最佳存档标题",[52,536,560,40],"最佳存档回报 "+data.best.toFixed(6)+"，完整跟踪 40/40",16.5,jade,true);
  text(s,"最佳存档解释",[52,584,557,34],"种子 0 在 5,120 万步达到峰值，两小时末回落至 "+data.after.toFixed(6)+"。",13.5,slate);
  text(s,"性能边界",[52,618,557,34],"仅 1 个种子的末点超过 0.82，尚未稳定达到论文参考值。",13.5,slate);
  text(s,"前向基准标题",[633,536,600,40],"Actor＋WM 的 GPU 前向吞吐更高",16.5,jade,true);
  text(s,"前向吞吐比较",[633,584,602,34],"相对 Actor＋物理仿真，批量 256 时为 "+data.ratio[0].toFixed(2)+" 倍，4,096 时为 "+data.ratio[1].toFixed(2)+" 倍。",13.5,slate);
  text(s,"前向基准范围",[633,618,600,34],"该倍率只覆盖前向计算，完整训练还要采集数据和更新参数。",13.5,slate);
  notes(s,[
    "我新增了两组 PPO 对照，均由本项目实现。PPO-Sim 直接从物理仿真采样。PPO-WM-online 从在线模型采样随机轨迹，断开计算图后做 PPO。官方 SuperMimic 用确定性 Actor 和穿过模型的梯度。",
    "3,072 万步是三组、三个种子都达到的最后一个共同物理档。A 实际采集 30,720,000 步，B 和 C 各采集 30,720,256 步，后两组还各分配了 393,216,000 个想象步。相同真实预算下 C 回报最高，不能把回报之比解释为节省的样本倍数。",
    "两小时末三组分别完成 19、53、110 条，共用分母 120。回报取累计奖励除以完整参考步数的 0.1 倍，提前终止也保留原分母。三种子 C 的末点回报均值为 0.8013，样本标准差为 0.0223。",
    "最高单点出现在种子 0 的第 51,200,256 步。该种子终点只完成 35 条。论文硬件、并行度及评分细节与本地不同，单个峰值不足以宣称稳定复现。",
    "前向基准固定相同的 BF16 Actor。批量 256 时，WM 与物理仿真分别为每秒 134,548 和 15,383 步。批量 4,096 时分别为 2,133,163 和 171,609 步。倍率取三次重复的吞吐中位数之比。"
  ],["曲线和表格按 d197204 的 S3、S4/seed1、S4/seed2 下 evidence/verified-scores/eval-per-clip.csv 合计 4,120 行重算。",
     "时间和物理档位见 comparison/results/S4/seed2/matched/matched-grid-observations.csv，末点见 S5/online/endpoints.csv。",
     "最佳点见 S3/c-training/late-checkpoint-scores.json。前向基准见 S2/M/summary.csv 的 actor_wm 与 actor_sim 两行。"]);
}

// 3. The seed-0 matched experiment and the seed-2 error diagnostic stay separate.
{
  const s=page("冻结世界模型后，模型内收益没有转化为物理跟踪能力",
    "两组共享冻结的世界模型、初始 Actor 与 Critic 及物理起点池。PPO 与 BPTT 各优化 1,000 轮，期间不采集新物理数据",
    "数据来源为 R1 冻结世界模型配对实验与开环预测诊断。WM 预测回报不含 Critic 末端价值，和物理归一化回报采用不同评分尺度。");
  heading(s,[52,150,655,40],"种子 0 的模型预测与独立物理评分");
  table(s,[52,208],[182,138,149,154],[52,60,60],
    [["指标","初始","PPO 优化后","BPTT 优化后"],
     ["WM 预测回报",...data.wm.map(v=>v.toFixed(4))],
     ["物理评估回报",...data.phys.map(v=>v.toFixed(6))]],"frozen");
  const [p,b]=data.steady;
  text(s,"更新速度",[52,398,638,41],"相同想象步数下，BPTT 稳态单轮计算约快 "+(p/b).toFixed(2)+" 倍",16,jade,true);
  text(s,"中位时间",[52,447,640,37],"单轮耗时中位数为 PPO "+p.toFixed(4)+" 秒、BPTT "+b.toFixed(4)+" 秒。",14,slate);
  heading(s,[726,150,510,40],"种子 2 的开环预测误差随步数累积");
  text(s,"误差口径",[727,195,502,35],"归一化状态 MSE，三条动作等权平均，对数纵轴",12.5,muted);
  plot(s,[716,232,515,257],["1 步","7 步","32 步"],[series("归一化状态 MSE",data.errors,jade,"circle",4.5)],true);
  text(s,"冻结实验观察",[52,508,1180,38],"第 200 至 1,000 轮共复评五次。三个种子下，PPO 与 BPTT 每次的完整跟踪数均为 0/3。",15.5,ink,true);
  text(s,"解释边界",[52,554,1180,36],"策略可能利用了模型误差，也可能出现 Critic 外推或策略分布偏移。现有证据支持持续采集物理数据并更新模型。",14,slate);
  text(s,"方向",[52,609,1175,39],"下一步可匹配 WM 监督与 Actor 想象时域，诊断动力学梯度质量，并评估 Transformer 与 AWM 世界模型。",14,jade,true);
  notes(s,[
    "我先用走、跑和冲刺三条动作训练初始策略，再设计冻结模型的配对实验。每个种子分别冻结一套世界模型，两支共享初始 Actor 均值、Critic、16,384 个物理起点和逐轮抽样索引。",
    "每支优化 1,000 轮，每轮 4,096 条轨迹各展开 32 步，合计 131,072,000 个想象步。用于独立评估的物理轨迹不会再送回模型训练。",
    "先沿表格每一行横向读。种子 0 的 BPTT 预测奖励从 2.0420 增至 2.3692，但独立物理执行从 38,613 步缩短到 167 步。PPO 末点也只执行 172 步。两种策略都失去了原先的 3/3 跟踪能力。",
    "3.94 倍只比较种子 0 第 5 至 1,000 轮的策略更新耗时中位数。含冷启动等开销的完整命令耗时比为 1.69 倍，单轮更快并不保证物理性能更好。",
    "右图单独取种子 2 的连续物理窗口。三条动作的平均归一化状态 MSE 随预测时域增长。策略利用模型误差（Model Exploitation）、价值外推和分布偏移仍需各自的消融实验。下一步可直接检验模型与物理回报对同一动作扰动的响应方向。"
  ],["冻结配对与计时见 comparison/results/S5/frozen/within-seed.csv、frozen-timing.csv，物理复测见 S4/d-seed0 至 d-seed2 的 paired-observations.csv。",
     "预测误差取 S4/d-seed2/wm-prediction-error.csv 的 normalized_mse 列，按 1、7、32 步分组，对 walk1_subject1、run1_subject5 和 sprint1_subject2 等权平均。",
     "机制解释与局限见 comparison/results/S5/FINAL_REPORT.md 和 LEARNING_HANDOFF.md。后续研究方向尚未验证。"]);
}

const draft=path.join(stage,"draft.pptx");
const candidatePath=path.join(stage,"candidate.pptx");
await (await PresentationFile.exportPptx(pres)).save(draft);
run(py,[path.join(src,"chart_axis.py"),draft,candidatePath],{stdio:"inherit"});
const finalPath=path.join(out,"SuperMimic-R0-R1.pptx");
await finalizePresentation({
  workspaceDir,candidatePath,finalPath,explicitTotalSlideCount:3,
  requiredNativeTableOwnerSlides:[2,3],requiredNativeChartOwnerSlides:[2,3],
  requiredEmbeddedWorkbookChartOwnerSlides:[2,3],
  pythonExecutable:py,integrityValidatorPath:path.join(tools,"inspect_presentation_package_integrity.py"),
  layoutValidatorPath:path.join(tools,"inspect_presentation_layout_geometry.py"),
  layoutArgs:["--expected-slide-size-emu","12192000,6858000","--validate-bullet-geometry",
    "--cover-role","none","--require-native-table-slide","2","--require-native-table-slide","3"],
  coverOmissionRequestQuote:"## 第一页：SuperMimic算法复现与技术架构\n页面以算法结构图为主，减少大段文字。如有真实G1仿真截图，可适当使用。",
  fontPolicy:{basis:"design",families:[font]},verifyArtifactToolImport:true,receiptPath:path.join(stage,"deck.validation.json")
});
console.log(finalPath);
