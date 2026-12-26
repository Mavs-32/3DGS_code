import base64,json,csv
from audit import art,runs,cases,stresses,expected
labels=dict(base='原始噪声',n1='测距随机 1 cm',n3='测距随机 3 cm',bias='深度偏大 2%',place='落点随机 3 cm',joint='三项叠加')
names=dict(A='原算法 · 22 cm',H='无标记 · 12 cm',C='逐个传递',D='滑动窗口')
def read(name):
    with (art/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
summary=read('summary.csv')
rows=read('episodes.csv')
assert {r['case'] for r in rows}==expected()
data={}
for r in rows:
    d=json.loads((runs/(r['case']+'.json')).read_text())
    a=d['trace']
    cut=a[::6]
    if cut[-1]!=a[-1]:cut.append(a[-1])
    data[r['case']]=dict(row=r,drops=[i['t'] for i in d['landmarks']],
        values=[[round(v['t'],3),round(v['actual'][0],4),round(v['estimated'][0],4)] for v in cut])
html="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Go2 行走中放置地标</title><style>
*{box-sizing:border-box}body{margin:0;background:#f1f5f6;font:16px/1.6 system-ui;color:#1a3044}main{margin:28px auto;padding:0 16px;max-width:1120px}
section{background:white;border:1px solid #d7e0e6;border-radius:16px;margin:18px 0;padding:20px}h1,h2,p{margin:5px 0 12px}h1{font-size:30px}h2{font-size:21px}p,small{color:#435b70}.over{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums}td,th{padding:8px 12px;text-align:right;border-bottom:1px solid #dee7ed}td:first-child,th:first-child{text-align:left}th{background:#e9f0f3}.accent,b{font-weight:650;color:#006857}.shots{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0;flex:1 1 210px}img{width:100%;border-radius:9px}figcaption{text-align:center}select{font:inherit;padding:6px;border:1px solid #acbccb;color:inherit;background:white;border-radius:6px;margin:5px}svg{width:100%;font:15px system-ui;fill:#34526c}.card{padding:10px;background:#eaf4f3;border-radius:8px;margin:10px 0}
</style><main><b>GO2　/　MUJOCO　·　162 次闭环仿真</b>
<h1>走廊里边走边贴码，能停准吗？</h1>
<p>出发前地面没有标记。启动后机器狗在身后放下首张码，以后每当里程计累计前进至少 0.8 米再放一张。后置相机解码并测距，定位器只能估计标记的位置。</p>
<section><h2>01　基础对照　·　每组 18 趟</h2><div class=over><table>
<tr><th>方案</th><th>达标</th><th>碰墙</th><th>结束距离均值</th><th>最大结束距离</th><th>纵向定位误差均值</th></tr>"""
for r in summary[:4]:
    html+=f"""<tr><td>{names[r['group']]}</td><td>{r['ok']}/{r['n']}</td><td>{r['hits']}</td>"""+''.join(f'<td>{float(r[k]):.2f} cm</td>' for k in ['end_cm','worst_cm','x_mae_cm'])+'</tr>'
html+='''</table></div><p>10、13、20 米目标，6 种路线与里程偏差组合，每种 3 个种子。首行保留 22 cm 刹车半径，其余均为 12 cm。达标要求控制器完成停车、真实平面误差 ≤ 22 cm，且未碰墙、未跌倒。失败趟次同样计入平均值。</p></section>
<section><h2>02　后置相机拍到了什么</h2><div class=shots>'''
for shot in json.loads((art/'frames.json').read_text()):
    src=base64.b64encode((art/shot['name']).read_bytes()).decode()
    ids='、'.join(map(str,shot['ids']))
    html+=f'<figure><img alt="检测到 {ids} 号码" src="data:image/png;base64,{src}"><figcaption>{shot["t"]} 秒　识别到编号 {ids}</figcaption></figure>'
html+='''</div><p>滑动窗口组，目标 20 米，里程低估 14%，种子 12014。用控制指令与传感器种子重放生成。图注显示检测器成功解码的编号，画面中还可能有未识别的码。</p></section>
<section><h2>03　只看 20 米路线　·　每格 9 趟</h2><div class=over><table>
<tr><th>后置相机或贴标扰动</th><th>逐个传递达标</th><th>滑动窗口达标</th><th>逐个传递结束距离</th><th>滑动窗口结束距离</th></tr>'''
for j in stresses:
    sub=[r for r in summary if r['suite']==j]
    html+=f"<tr><td>{labels[j]}</td>"+''.join(f"<td>{r['ok']}/9</td>" for r in sub)+''.join(f"<td>{float(r['end_cm']):.2f} cm</td>" for r in sub)+'</tr>'
html+='''</table></div><p>原始噪声行复用基础对照的 20 米子集。随机深度误差每帧对全部有效像素加同一偏移。落点误差按每张码的纵横两个方向分别抽样。数值均为标准差。三项叠加包括 3 cm 测距噪声、2% 深度正偏差和 3 cm 贴标误差。</p></section>
<section><h2>04　对比同一工况下的行走过程</h2><div><select id="scene" aria-label="工况">'''
for x,b in cases:
    label={'fixed':'低估 14%','vary':'分段变化','high':'高估 14%'}[b]
    html+=f'<option value="{x}_{b}">{x} m · {label}</option>'
html+='</select><select id="stress" aria-label="扰动">'+''.join(f'<option value="{j}">{labels[j]}</option>' for j in stresses)+'''</select>
<select id="seed" aria-label="种子"><option>12014</option><option>12015</option><option>12016</option></select>
<select id="mode" aria-label="曲线"><option value="err">纵向定位误差</option><option value="path">实际位置</option></select></div>
<label><input id="baseline" type="checkbox"> 同时显示无标记组（仅原始噪声）</label>
<div id="legend" class="card"></div><svg id="chart" viewBox="0 0 960 360"></svg>
<p id="tip"></p><div class=over><table id="episode"></table></div>
<p>误差为估计位置减实际位置，正值表示高估进度。绿色短竖线是滑动窗口组贴码时刻。曲线每 0.2 秒取样并保留末帧。途中误差使用每趟 30 Hz 的纵向绝对误差均值，包含刹车阶段。仿真假设地标贴地固定，未模拟贴标机构动力学、打滑脱落或遮挡。</p></section>
</main><script>const data='''+json.dumps(data,separators=(',',':'))+';const names='+json.dumps(names,ensure_ascii=False)+''';
const el=k=>document.getElementById(k),colors={A:'#7f658d',H:'#62717e',C:'#c94c1f',D:'#00785e'};
function draw(){
let scene=el('scene').value,goal=Number(scene.split('_')[0]),err=el('mode').value==='err';
if(goal!=20)el('stress').value='base';
el('stress').disabled=goal!=20;
let stress=el('stress').value;
el('baseline').disabled=stress!='base';
const groups=Array.from(stress==='base'&&el('baseline').checked?'AHCD':'CD');
let series=groups.map(g=>data[[g,scene,el('seed').value,stress].join('_')]);
let tmax=Math.ceil(Math.max(...series.map(s=>+s.row.seconds))/5)*5;
const value=p=>err?(p[2]-p[1])*100:p[1],limit=err?Math.max(5,Math.ceil(Math.max(...series.flatMap(s=>s.values.map(v=>Math.abs(value(v)))))/5)*5):Math.ceil(Math.max(goal,...series.flatMap(s=>s.values.map(value)))+1);
const x=t=>64+864*t/tmax,y=v=>err?174-137*v/limit:310-270*v/limit;
let h='';
for(let i=0;i<=4;i++){let v=err?limit*(i/2-1):limit*i/4;h+='<path d="M64 '+y(v)+'H928" stroke="#d8e2e9"/><text x="56" y="'+(y(v)+5)+'" text-anchor="end">'+(+v.toFixed(2))+'</text>'}
for(let i=0;i<=5;i++){let t=i*tmax/5;h+='<text x="'+x(t)+'" y="345" text-anchor="middle">'+t+' s</text>'}
h+='<path d="M64 '+y(err?0:goal)+'H928" stroke="#1f354a" stroke-dasharray="4 6"/>';
for(let t of series.at(-1).drops)h+='<path stroke="#00785e" d="M'+x(t)+' 6v13"/>';
let table='<tr><th>方案</th><th>结果</th><th>结束距离</th><th>途中误差</th><th>贴码数</th><th>多码同框帧数</th></tr>';
for(let s of series){
 let r=s.row;
 h+='<polyline stroke="'+colors[r.group]+'" points="'+s.values.map(p=>x(p[0])+','+y(value(p))).join(' ')+'" stroke-width="2.5" fill="none"/>';
 table+='<tr><td>'+names[r.group]+'</td><td>'+(+r.success?'达标':+r.collision?'碰墙':'未达标')+'</td><td>'+Number(r.final_cm).toFixed(2)+' cm</td><td>'+Number(r.mean_abs_x_cm).toFixed(2)+' cm</td><td>'+r.drop+'</td><td>'+r.multi+'</td></tr>';
}
el('chart').innerHTML=h;el('episode').innerHTML=table;
el('legend').innerHTML=groups.map(g=>'<strong style="color:'+colors[g]+'">━ '+names[g]+'</strong>').join('　　 ')+(err?'　｜　误差 (cm)':'　｜　位置 (m)');
el('tip').textContent=err?'虚线表示定位误差为零。':'虚线表示目标位置。';
}
for(let id of ['scene','stress','seed','mode','baseline'])el(id).onchange=draw;
draw();</script></html>'''
(art/'report.html').write_text(html,encoding='utf-8')
