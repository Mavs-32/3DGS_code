import json
from pathlib import Path
root=Path(__file__).resolve().parent
data={}
routes={}
for f in sorted((root/'runs_fixed').glob('*_*.json')):
    d=json.loads(f.read_text())
    s=d['summary']
    r=lambda x:round(x,4)
    pts=lambda a:[r(a[0]),r(a[1])]
    route=[pts(a) for a in d['route']]
    assert routes.setdefault(s['goal_m'],route)==route
    data[f.stem]=dict(tr=[[*pts(p['actual']),*pts(p['estimated'])] for p in d['trace']],
        tags=[[round(t['t']*30),*pts([t['x'],t['y']])] for t in d['landmarks']],
        contact=round(30*s['contact']['t']) if s['contact'] else -1,
        end=round(100*s['last']['remaining'],2),status='达标' if s['reached'] and not s['fallen'] and not s['contact'] else '未达标')
assert len(data)==162
h="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Go2 轨迹回放</title><style>
body{margin:0;background:#f3f6f8;color:#172f44;font:16px/1.65 system-ui}main{max-width:1180px;margin:24px auto;padding:0 16px}h1,h2{margin:0 0 8px}h2{font-size:19px}section{padding:18px;background:white;border-radius:14px;margin:16px 0;border:1px solid #dce5ec}select,button{font:inherit;padding:6px;border:1px solid #c3d3da;border-radius:7px;background:white;color:inherit;margin:5px 3px;cursor:pointer}button{background:#126f70;color:white;padding:6px 16px}small,p{color:#456076;margin:6px 0}label{white-space:nowrap;margin:0 10px 0 0}canvas{width:100%;display:block}#strip{display:flex;align-items:center}#t{flex:1;min-width:90px;accent-color:#007d80}#time{min-width:80px}#info{font-variant-numeric:tabular-nums;border-radius:8px;background:#ebf5f2;padding:10px}input{accent-color:#007d80}#pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}#full{min-width:750px}.scroll{overflow:auto} @media(max-width:720px){#pair{grid-template-columns:1fr}body{font-size:14px}section{padding:10px}main{padding:0 9px}}
</style><main><h1>Go2 走廊轨迹回放</h1><p>162 趟闭环仿真 · 30 Hz 机身中心记录 · 长度单位为米</p>
<section><select id="scene" aria-label="路线"><option value="20_fixed">20 米 · 里程低估 14%</option><option value="20_high">20 米 · 里程高估 14%</option><option value="20_vary">20 米 · 里程分段变化</option><option value="10_fixed">10 米 · 里程低估 14%</option><option value="10_vary">10 米 · 里程分段变化</option><option value="13_fixed">13 米 · 里程低估 14%</option></select>
<select id="group" aria-label="策略"><option value="D">D · 滑动窗口</option><option value="C">C · 逐个传递</option><option value="A">A · 原算法</option><option value="H">H · 仅调整刹车</option></select>
<select id="stress" aria-label="扰动"><option value="base">原始噪声</option><option value="bias" selected>深度偏大 2%</option><option value="n1">测距随机 1 cm</option><option value="n3">测距随机 3 cm</option><option value="place">贴码随机 3 cm</option><option value="joint">三项叠加</option></select>
<select id="seed" aria-label="种子"><option>12014</option><option>12015</option><option>12016</option></select>
<p id="hint"></p>
<div id="strip"><button id="play">播放</button><input aria-label="时间" type="range" id="t" min="0" step="1"><span id="time"></span><button id="end">末帧</button></div>
<div id="info"></div></section>
<section><h2>整条走廊</h2>
<div><b style="color:#007d80">━ 实际轨迹</b>　　 <label style="color:#255ec4"><input type="checkbox" id="est" checked>估计轨迹</label><label style="color:#9154ac"><input type="checkbox" id="plan" checked>规划路线</label><label style="color:#bb6400"><input type="checkbox" id="tags" checked>贴码中心</label> <span style="color:#ce4041">◎ 目标与 22 cm 验收范围</span></div>
<div class="scroll"><canvas id="full" width="2400" height="300"></canvas></div>
<div id="pair"><div><h2>机身附近</h2><canvas id="here" width="1100" height="800"></canvas></div><div><h2>目标附近</h2><canvas id="there" width="1100" height="800"></canvas></div></div>
<p id="pos"></p><small>按 4 倍速播放，也可以拖动时间条。圆点代表机身中心，碰墙由 MuJoCo 的接触记录判定。贴码图标按首次放下时刻显示，尺寸仅为示意。所有视图横纵等比例，显示到当前时刻为止的轨迹。</small></section></main>
<script>const runs="""+json.dumps(data,separators=(',',':'))+""",routes="""+json.dumps(routes,separators=(',',':'))+""";
const $=k=>document.getElementById(k);
let run,goal,anim=0,last;
function stop(){cancelAnimationFrame(anim);anim=0;$('play').textContent='播放'}
function select(){
 stop();goal=Number($('scene').value.split('_')[0]);
 const on=goal==20&&'CD'.includes($('group').value);
 $('stress').disabled=!on;if(!on)$('stress').value='base';
 $('hint').textContent=on?'可比较不同测距误差和贴标误差。':'附加扰动仅在 20 米的 C、D 两组测试。';
 run=runs[['group','scene','seed','stress'].map(k=>$(k).value).join('_')];
 $('t').max=run.tr.length-1;$('t').value=$('t').max;draw();
}
function plot(id,l,r,index){
 const canvas=$(id),ctx=canvas.getContext('2d'),w=canvas.width/2,h=canvas.height/2;
 ctx.setTransform(2,0,0,2,0,0);ctx.clearRect(0,0,w,h);
 const sc=(w-50)/(r-l),cx=x=>25+(x-l)*sc,cy=y=>h/2-12-y*sc;
 const stroke=(pts,col,width,dash=[],n=pts.length,i=0)=>{
 ctx.beginPath();ctx.setLineDash(dash);ctx.strokeStyle=col;ctx.lineWidth=width;
 for(let j=0;j<n;j++){let p=pts[j];ctx.lineTo(cx(p[i]),cy(p[i+1]))}ctx.stroke();ctx.setLineDash([])};
 const dot=(x,y,rad,col,fill)=>{ctx.beginPath();ctx.arc(cx(x),cy(y),rad,0,Math.PI*2);ctx.strokeStyle=col;ctx.lineWidth=2;if(fill){ctx.fillStyle=fill;ctx.fill()}ctx.stroke()};
 ctx.fillStyle='#f1f6f9';ctx.fillRect(cx(-1),cy(.8),22*sc,1.6*sc);
 ctx.font='15px system-ui';ctx.fillStyle='#526b80';ctx.textAlign='center';
 for(let x=Math.ceil(l*2)/2;x<=r;x+=.5){if(id==='full'&&x%2!=0)continue;stroke([[x,-.8],[x,.8]],'#d6e2ec',1);ctx.fillText(x,cx(x),cy(-.8)+24)}
 for(let y of [-.4,0,.4])stroke([[l,y],[r,y]],'#d6e2ec',1);
 stroke([[-1,-.8],[21,-.8],[21,.8],[-1,.8],[-1,-.8]],'#8198a7',4);
 ctx.save();ctx.beginPath();ctx.rect(25,0,w-50,h);ctx.clip();
 const p=run.tr[index];
 if($('plan').checked)stroke(routes[goal],'#9154ac',2.3,[9,5]);
 stroke(run.tr,'#007d80',3.5,[],index+1);
 if($('est').checked){stroke(run.tr,'#255ec4',2.1,[4,5],index+1,2);dot(p[2],p[3],5,'white','#255ec4')}
 if($('tags').checked){ctx.fillStyle='#d37b08';for(const [t,x,y] of run.tags)if(t<=index)ctx.fillRect(cx(x)-4,cy(y)-4,8,8)}
 dot(goal,0,.22*sc,'#ce4041');dot(goal,0,3,'#ce4041','#ce4041');dot(p[0],p[1],6,'white','#007d80');ctx.restore();
}
function draw(){
 const i=+$('t').value,p=run.tr[i],a=Math.max(-1,Math.min(18.5,p[0]-1.25));
 plot('full',-1,21,i);plot('here',a,a+2.5,i);plot('there',goal-1.5,goal+1,i);
 $('time').textContent=(i/30).toFixed(1)+' 秒';
 $('info').textContent='距目标 '+(100*Math.hypot(goal-p[0],p[1])).toFixed(1)+' cm　·　已贴 '+run.tags.filter(q=>q[0]<=i).length+' 张码'+(run.contact>=0&&i>=run.contact?'　·　已碰墙':'')+(i===run.tr.length-1?'　·　最终'+run.status+'，误差 '+run.end.toFixed(2)+' cm':'');
 $('pos').textContent='实际位置 ('+p.slice(0,2).map(x=>x.toFixed(3)).join(', ')+')　　估计位置 ('+p.slice(2,4).map(x=>x.toFixed(3)).join(', ')+')　　目标 ('+goal+', 0)';
}
for(let k of ['scene','stress','group','seed'])$(k).onchange=select;
for(let k of ['est','plan','tags'])$(k).onchange=draw;
$('t').oninput=()=>{stop();draw()};$('end').onclick=()=>{stop();$('t').value=$('t').max;draw()};
$('play').onclick=()=>{if(anim){stop();return}if(+$('t').value===+$('t').max)$('t').value=0;
 $('play').textContent='暂停';last=performance.now()-Number($('t').value)/.12;
 function tick(now){$('t').value=Math.min(+$('t').max,Math.floor((now-last)*.12));draw();if(+$('t').value>=+$('t').max)stop();else anim=requestAnimationFrame(tick)}
 anim=requestAnimationFrame(tick)};
select();</script></html>"""
(root/'results_fixed/path_view.html').write_text(h)
