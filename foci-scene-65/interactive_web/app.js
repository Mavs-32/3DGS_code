"use strict";

const $ = id => document.getElementById(id);
let config = null, state = null, pending = null, cloud = null;
let choosingRoute = false, routeDraft = null, mapView = null, mapDrag = null, mapDragged = false;
let yaw = -0.48, pitch = 0.68, zoom = 0.24;
let dragging = false, lastPointer = null, noticeUntil = 0, uploading = false;
const sceneCanvas = $("scene"), mapCanvas = $("map");
const gl = sceneCanvas.getContext("webgl", {antialias: true, alpha: false});

async function api(path, body) {
  const options = body === undefined ? {} : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)};
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw Error(data.error || `HTTP ${response.status}`);
  return data;
}
function message(text, error = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", error);
  noticeUntil = Date.now() + (error ? 5500 : 2800);
}
function selectedKind() { return document.querySelector('input[name="kind"]:checked').value; }
function xyString(p) { return `(${p[0].toFixed(2)}, ${p[1].toFixed(2)})`; }
function fitCanvas(canvas) {
  const ratio = Math.min(devicePixelRatio || 1, 2);
  const w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}

function fitMapView() {
  if (!config) return;
  mapView = {center: [config.origin[0] + config.shape[0] * config.resolution / 2,
                      config.origin[1] + config.shape[1] * config.resolution / 2], zoom: 1};
}
function mapTransform() {
  const origin = config.origin, end = [origin[0] + config.shape[0] * config.resolution, origin[1] + config.shape[1] * config.resolution];
  const pad = 22 * Math.min(devicePixelRatio || 1, 2);
  if (!mapView) fitMapView();
  const fit = Math.min((mapCanvas.width - 2 * pad) / (end[0] - origin[0]), (mapCanvas.height - 2 * pad) / (end[1] - origin[1]));
  const scale = fit * mapView.zoom;
  return {origin, end, scale,
    point: p => [mapCanvas.width / 2 + (p[0] - mapView.center[0]) * scale,
                 mapCanvas.height / 2 - (p[1] - mapView.center[1]) * scale],
    inverse: p => [mapView.center[0] + (p[0] - mapCanvas.width / 2) / scale,
                   mapView.center[1] - (p[1] - mapCanvas.height / 2) / scale]};
}
function mapClickPosition(event) {
  const rect = mapCanvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) * mapCanvas.width / rect.width;
  const y = (event.clientY - rect.top) * mapCanvas.height / rect.height;
  const m = mapTransform();
  return m.inverse([x, y]);
}
function drawMap() {
  if (!config || !state) return;
  fitCanvas(mapCanvas);
  const ctx = mapCanvas.getContext("2d"), m = mapTransform(), rr = config.resolution * m.scale;
  ctx.fillStyle = "#0a1521"; ctx.fillRect(0, 0, mapCanvas.width, mapCanvas.height);
  ctx.fillStyle = "#1a2d36";
  const sx = config.shape[1];
  for (const index of config.coverage || []) {
    const ix = Math.floor(index / sx), iy = index % sx;
    const p = m.point([m.origin[0] + ix * config.resolution, m.origin[1] + (iy + 1) * config.resolution]);
    ctx.fillRect(p[0], p[1], Math.max(1, Math.ceil(rr)), Math.max(1, Math.ceil(rr)));
  }
  ctx.fillStyle = "#45515c";
  for (const index of config.occupied) {
    const ix = Math.floor(index / sx), iy = index % sx;
    const p = m.point([m.origin[0] + ix * config.resolution, m.origin[1] + (iy + 1) * config.resolution]);
    ctx.fillRect(p[0], p[1], Math.ceil(rr), Math.ceil(rr));
  }
  function line(points, color, width, dash = []) {
    if (!points || points.length < 2) return;
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.beginPath();
    points.forEach((p, i) => { const q = m.point(p); i ? ctx.lineTo(...q) : ctx.moveTo(...q); });
    ctx.stroke(); ctx.setLineDash([]);
  }
  line(state.initial_route, "#f4aa55", 2.2, [6, 4]);
  line(state.route, "#4daeff", 3.4);
  line(state.trace, "#4adc95", 2.5);
  if (state.route.length || state.initial_route.length) {
    const goal = m.point(state.goal);
    ctx.fillStyle = "#e54f5c"; ctx.beginPath(); ctx.arc(...goal, 5, 0, 2 * Math.PI); ctx.fill();
  }
  for (const [i, waypoint] of (state.waypoints || []).entries()) {
    const q = m.point(waypoint); ctx.fillStyle = "#bb7ee7"; ctx.beginPath();
    ctx.arc(...q, 7, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = "white"; ctx.font = "bold 10px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(String(i + 1), q[0], q[1] + 3);
  }
  for (const o of state.obstacles) {
    const p = m.point(o.position);
    if (o.kind === "moving") line([o.start, o.end], "#db77fa", 1.4, [4, 4]);
    ctx.fillStyle = o.kind === "moving" ? "#c76aeb88" : "#f15c6388";
    ctx.strokeStyle = o.kind === "moving" ? "#df93ff" : "#ff8185"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(...p, Math.max(o.radius * m.scale, 5), 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "white"; ctx.font = "bold 11px sans-serif"; ctx.textAlign = "center"; ctx.fillText(o.id, p[0], p[1] + 4);
  }
  if (pending) {
    const p = m.point(pending);
    ctx.strokeStyle = "#d397f8"; ctx.lineWidth = 2; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.arc(...p, 10, 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]);
  }
  if (routeDraft) {
    const points = [routeDraft.start, ...routeDraft.waypoints, routeDraft.goal].filter(Boolean);
    line(points, "#d79bef", 2, [5, 4]);
    for (const [i, point] of points.entries()) {
      const q = m.point(point), label = i === 0 ? "起" : (routeDraft.goal && i === points.length - 1 ? "终" : String(i));
      ctx.fillStyle = i === 0 ? "#44dd9a" : label === "终" ? "#ef6a70" : "#c080e9";
      ctx.beginPath(); ctx.arc(...q, 8, 0, 2 * Math.PI); ctx.fill();
      ctx.fillStyle = "#fff"; ctx.font = "bold 10px sans-serif"; ctx.textAlign = "center";
      ctx.fillText(label, q[0], q[1] + 3);
    }
  }
  const d = state.dog, p = m.point(d), a = d[2];
  ctx.save(); ctx.translate(...p); ctx.rotate(-a);
  ctx.fillStyle = "#80e8be"; ctx.strokeStyle = "#0c513b"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(13, 0); ctx.lineTo(-10, -8); ctx.lineTo(-10, 8); ctx.closePath(); ctx.fill(); ctx.stroke(); ctx.restore();
  ctx.fillStyle = "#a8bdd2"; ctx.font = "11px sans-serif"; ctx.textAlign = "left";
  ctx.fillText(`X ${d[0].toFixed(2)}   Y ${d[1].toFixed(2)}`, 12, 19);
}

let program, buffer, cloudBuffer, colorLoc, posLoc, centerLoc, yawLoc, pitchLoc, zoomLoc, aspectLoc, pointLoc;
function shader(type, source) {
  const s = gl.createShader(type); gl.shaderSource(s, source); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s));
  return s;
}
function setupGL() {
  if (!gl) { message("浏览器不支持 WebGL；俯视交互仍可使用。", true); return; }
  const vertex = `attribute vec3 a_position; attribute vec3 a_color;
  uniform vec3 u_center; uniform float u_yaw, u_pitch, u_zoom, u_aspect, u_point;
  varying vec3 v_color;
  void main(){vec3 p=a_position-u_center;float c=cos(u_yaw),s=sin(u_yaw);float X=c*p.x-s*p.y,Y=s*p.x+c*p.y;
  float V=sin(u_pitch)*Y+cos(u_pitch)*p.z;float D=cos(u_pitch)*Y-sin(u_pitch)*p.z;
  gl_Position=vec4(X*u_zoom/u_aspect,V*u_zoom,D*0.02,1.0);gl_PointSize=u_point;v_color=a_color;}`;
  const fragment = `precision highp float; varying vec3 v_color; uniform float u_point;
  void main(){if(u_point>2.0 && length(gl_PointCoord-vec2(0.5))>0.5)discard;gl_FragColor=vec4(v_color,1.0);}`;
  program = gl.createProgram(); gl.attachShader(program, shader(gl.VERTEX_SHADER, vertex)); gl.attachShader(program, shader(gl.FRAGMENT_SHADER, fragment)); gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  posLoc = gl.getAttribLocation(program, "a_position"); colorLoc = gl.getAttribLocation(program, "a_color");
  centerLoc = gl.getUniformLocation(program, "u_center"); yawLoc = gl.getUniformLocation(program, "u_yaw");
  pitchLoc = gl.getUniformLocation(program, "u_pitch"); zoomLoc = gl.getUniformLocation(program, "u_zoom");
  aspectLoc = gl.getUniformLocation(program, "u_aspect"); pointLoc = gl.getUniformLocation(program, "u_point");
  buffer = gl.createBuffer(); cloudBuffer = gl.createBuffer();
  gl.clearColor(.035, .067, .105, 1); gl.enable(gl.DEPTH_TEST);
}
function drawArray(values, mode, size, staticCloud = false) {
  if (!values || !values.length) return;
  const data = staticCloud ? values : new Float32Array(values);
  gl.bindBuffer(gl.ARRAY_BUFFER, staticCloud ? cloudBuffer : buffer);
  if (!staticCloud) gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
  gl.vertexAttribPointer(posLoc, 3, gl.FLOAT, false, 24, 0); gl.enableVertexAttribArray(posLoc);
  gl.vertexAttribPointer(colorLoc, 3, gl.FLOAT, false, 24, 12); gl.enableVertexAttribArray(colorLoc);
  gl.uniform1f(pointLoc, size);
  gl.drawArrays(mode, 0, data.length / 6);
}
function add(out, p, c) { out.push(p[0], p[1], p[2], c[0], c[1], c[2]); }
function pathVertices(path, color, z = -.79) {
  const out = []; for (const p of path) add(out, [p[0], p[1], z], color); return out;
}
function dogVertices(pose) {
  const out = [], a = pose[2], c = Math.cos(a), s = Math.sin(a), color = [.41, .9, .72];
  function point(x, y, z) {return [pose[0] + c*x-s*y, pose[1] + s*x+c*y, z];}
  function line(p, q) {add(out, p, color); add(out, q, color);}
  const corners = [point(.294,.11,-.63),point(.294,-.11,-.63),point(-.294,-.11,-.63),point(-.294,.11,-.63)];
  for(let i=0;i<4;i++){line(corners[i],corners[(i+1)%4]);line(corners[i],point(i<2?.24:-.24,i===0||i===3?.09:-.09,-.98));}
  line(point(.294,.11,-.63),point(.38,.11,-.72));line(point(.294,-.11,-.63),point(.38,-.11,-.72));
  line(point(.38,.11,-.72),point(.38,-.11,-.72));line(point(0,0,-.61),point(.43,0,-.61));
  return out;
}
function obstacleVertices(o) {
  const out = [], p = o.position, r = o.radius, color = o.kind === "moving" ? [.81,.45,.95] : [.97,.33,.36];
  for(let i=0;i<16;i++){
    const a=i*2*Math.PI/16,b=(i+1)*2*Math.PI/16;
    const x=[p[0]+r*Math.cos(a),p[1]+r*Math.sin(a)], y=[p[0]+r*Math.cos(b),p[1]+r*Math.sin(b)];
    for(const z of [-.98,-.14]){add(out,[...x,z],color);add(out,[...y,z],color);}
    if(i%4===0){add(out,[...x,-.98],color);add(out,[...x,-.14],color);}
  }
  return out;
}
function draw3D() {
  if (!gl || !program || !config || !state) return;
  fitCanvas(sceneCanvas); gl.viewport(0,0,sceneCanvas.width,sceneCanvas.height);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  gl.useProgram(program);
  const route = state.initial_route;
  gl.uniform3f(centerLoc,(config.origin[0]+config.origin[0]+config.shape[0]*config.resolution)/2,
                       (config.origin[1]+config.origin[1]+config.shape[1]*config.resolution)/2,-.55);
  gl.uniform1f(yawLoc,yaw);gl.uniform1f(pitchLoc,pitch);gl.uniform1f(zoomLoc,zoom);
  gl.uniform1f(aspectLoc,sceneCanvas.width/sceneCanvas.height);
  if (cloud) {
    gl.enable(gl.DEPTH_TEST);gl.bindBuffer(gl.ARRAY_BUFFER,cloudBuffer);
    drawArray(cloud,gl.POINTS,2.3,true);
  }
  gl.disable(gl.DEPTH_TEST);
  drawArray(pathVertices(route,[.98,.64,.26]),gl.LINE_STRIP,1);
  drawArray(pathVertices(state.route,[.22,.68,1]),gl.LINE_STRIP,1);
  drawArray(pathVertices(state.trace,[.25,.87,.51],-.76),gl.LINE_STRIP,1);
  for(const o of state.obstacles) drawArray(obstacleVertices(o),gl.LINES,1);
  drawArray(dogVertices(state.dog),gl.LINES,1);
  const p=state.dog;drawArray([p[0],p[1],-.62,.44,1,.73],gl.POINTS,9);
}

async function addObstacle(start, end) {
  const kind = selectedKind(), radius = Number($("radius").value), speed = Number($("speed").value);
  try {
    const o = await api("/api/obstacles",{kind,start,end:end||start,radius,speed});
    message(`${kind === "static" ? "静态" : "移动"}障碍 #${o.id} 已加入 ${xyString(start)}。仿真会检查并调整路线。`);
    pending = null;
    await refresh();
  } catch(e) { message(e.message,true); pending = null; }
}
function cancelPlacement() {
  pending = null; choosingRoute = false; routeDraft = null;
  $("chooseRoute").classList.remove("active");
  $("mapHint").textContent = "已取消点选";
  drawMap();
}
$("chooseRoute").addEventListener("click", () => {
  if (!state || uploading || state.running || state.time > 0) {
    message("请先点击“重置位置”，再选择起点和终点", true); return;
  }
  choosingRoute = !choosingRoute; routeDraft = choosingRoute ? {start:null, goal:null, waypoints:[]} : null; pending = null;
  $("chooseRoute").classList.toggle("active", choosingRoute);
  $("mapHint").textContent = choosingRoute ? "第一步：在可通行区域点起点，再点终点" : "已取消路线点选";
  drawMap();
});
$("undoWaypoint").addEventListener("click", () => {
  if (!routeDraft) return;
  if (routeDraft.waypoints.length) routeDraft.waypoints.pop();
  else if (routeDraft.goal) routeDraft.goal = null;
  else routeDraft.start = null;
  $("mapHint").textContent = routeDraft.goal ? `已有 ${routeDraft.waypoints.length} 个途经点；可继续点选或生成路线` : "重新点击起点和终点";
  drawMap();
});
$("commitRoute").addEventListener("click", async () => {
  if (!routeDraft || !routeDraft.start || !routeDraft.goal) {
    message("请先在地图上点选起点和终点", true); return;
  }
  try {
    state = await api("/api/route", routeDraft);
    const count = routeDraft.waypoints.length;
    cancelPlacement();
    message(`FOCI 正在优化轨迹${count ? `，包含 ${count} 个途经点` : ""}。`);
    updateStatus(); drawMap(); draw3D();
  } catch (error) { message(error.message, true); }
});
$("restoreRoute").addEventListener("click", async () => {
  try {
    state = await api("/api/route", {restore: true});
    cancelPlacement(); message("已恢复原始 FOCI 起点、终点和路线");
    updateStatus(); drawMap(); draw3D();
  } catch (e) { message(e.message, true); }
});
mapCanvas.addEventListener("click", async e => {
  if (!config || uploading || mapDragged || e.shiftKey) { mapDragged = false; return; }
  const p = mapClickPosition(e);
  const edge = config.origin.map((v,i)=>v+config.shape[i]*config.resolution);
  if (p.some((v,i)=>v<config.origin[i]||v>edge[i])) {message("请在地图范围内点击",true);return;}
  if (choosingRoute) {
    if (!routeDraft.start) { routeDraft.start = p; $("mapHint").textContent = `起点 ${xyString(p)}；请点击终点`; }
    else if (!routeDraft.goal) { routeDraft.goal = p; $("mapHint").textContent = "可继续点最多 3 个途经点，再点击“生成 FOCI 路线”"; }
    else if (routeDraft.waypoints.length < 3) { routeDraft.waypoints.push(p); $("mapHint").textContent = `已选 ${routeDraft.waypoints.length} 个途经点；点击“生成 FOCI 路线”`; }
    else message("最多 3 个途经点", true);
    drawMap();
    return;
  }
  if (selectedKind()==="static") return addObstacle(p);
  if (!pending) { pending=p; $("mapHint").textContent=`移动起点 ${xyString(p)}；再点终点`; drawMap(); }
  else {const a=pending;pending=null;$("mapHint").textContent="选类型后在地图点击放置";await addObstacle(a,p);}
});
mapCanvas.addEventListener("contextmenu",e=>{e.preventDefault();cancelPlacement();});
window.addEventListener("keydown",e=>{if(e.key==="Escape")cancelPlacement();});
$("fitMap").addEventListener("click",()=>{fitMapView();drawMap();});
$("expandMap").addEventListener("click",()=>{$("expandMap").textContent=$('mapCard').classList.toggle("expanded")?"收起地图":"放大地图";drawMap();});
mapCanvas.addEventListener("pointerdown",e=>{
  if(e.button!==1 && !e.shiftKey)return;
  e.preventDefault();mapDrag=[e.clientX,e.clientY];mapDragged=false;mapCanvas.setPointerCapture(e.pointerId);
});
mapCanvas.addEventListener("pointermove",e=>{
  if(!mapDrag || !config)return;
  const dx=(e.clientX-mapDrag[0])*mapCanvas.width/mapCanvas.clientWidth;
  const dy=(e.clientY-mapDrag[1])*mapCanvas.height/mapCanvas.clientHeight;
  if(Math.abs(dx)+Math.abs(dy)>1)mapDragged=true;
  const scale=mapTransform().scale;
  mapView.center[0]-=dx/scale;mapView.center[1]+=dy/scale;
  mapDrag=[e.clientX,e.clientY];drawMap();
});
mapCanvas.addEventListener("pointerup",()=>{mapDrag=null;setTimeout(()=>{mapDragged=false;},0);});
mapCanvas.addEventListener("pointercancel",()=>{mapDrag=null;});
mapCanvas.addEventListener("wheel",e=>{
  if(!config)return;
  e.preventDefault();const before=mapClickPosition(e);
  mapView.zoom=Math.max(1,Math.min(18,mapView.zoom*Math.exp(-e.deltaY*.001)));
  const after=mapClickPosition(e);
  mapView.center[0]+=before[0]-after[0];mapView.center[1]+=before[1]-after[1];drawMap();
},{passive:false});
sceneCanvas.addEventListener("pointerdown",e=>{dragging=true;lastPointer=[e.clientX,e.clientY];sceneCanvas.setPointerCapture(e.pointerId);});
sceneCanvas.addEventListener("pointerup",()=>dragging=false);
sceneCanvas.addEventListener("pointermove",e=>{if(!dragging)return;yaw+=(e.clientX-lastPointer[0])*.008;pitch=Math.max(.15,Math.min(1.35,pitch+(e.clientY-lastPointer[1])*.006));lastPointer=[e.clientX,e.clientY];draw3D();});
sceneCanvas.addEventListener("wheel",e=>{e.preventDefault();zoom=Math.max(.08,Math.min(.8,zoom*Math.exp(-e.deltaY*.001)));draw3D();},{passive:false});
document.querySelectorAll('input[name="kind"]').forEach(x=>x.addEventListener("change",()=>{cancelPlacement();$("mapHint").textContent=selectedKind()==="moving"?"点移动起点，再点终点":"点击地图放置静态障碍";}));
$("import3dgs").addEventListener("click",()=>$("sceneFile").click());
$("sceneFile").addEventListener("change",()=>{
  const file=$("sceneFile").files[0];if(!file)return;
  const floor=$("floorZ").value.trim()||"auto";
  const query=new URLSearchParams({floor_z:floor,min_height:$("minHeight").value,max_height:$("maxHeight").value,
    min_opacity:$("minOpacity").value,voxel_size:$("voxelSize").value});
  uploading=true;cancelPlacement();message(`正在上传 ${file.name}…`);
  const xhr=new XMLHttpRequest();xhr.open("POST",`/api/import?${query}`);
  xhr.setRequestHeader("X-Filename",encodeURIComponent(file.name));
  xhr.upload.onprogress=e=>{if(e.lengthComputable)message(`上传 ${file.name}：${Math.round(e.loaded/e.total*100)}%；上传后将转换地图`);};
  xhr.upload.onload=()=>message("上传完成，正在筛选高斯并重建地图…");
  xhr.onerror=()=>{uploading=false;message("上传连接中断，请重试",true);};
  xhr.onload=async()=>{
    uploading=false;$("sceneFile").value="";
    try{
      const result=JSON.parse(xhr.responseText);
      if(xhr.status!==200)throw Error(result.error||`HTTP ${xhr.status}`);
      await loadScene();
      $("importHint").textContent=`已导入 ${file.name}：地面 Z=${result.floor_z}，预览 ${result.preview_voxel_gaussians.toLocaleString()} 点，投影障碍 ${result.projected_obstacle_gaussians.toLocaleString()} 点。请检查地图并选择起终点。`;
      message("场景已转换。请在地图中选择起点、终点和可选途经点。")
    }catch(error){message("导入失败："+error.message,true);await refresh();}
  };
  xhr.send(file);
});
$("restoreScene").addEventListener("click",async()=>{
  if(uploading)return;
  try{await api("/api/scene",{restore:true});await loadScene();cancelPlacement();message("已恢复示例场景");}
  catch(e){message(e.message,true);}
});
for(const [id,action] of [["start","start"],["pause","pause"],["reset","reset"],["clear","clear"]]) $(id).addEventListener("click",async()=>{
  try { await api("/api/control",{action}); if(action==="reset"||action==="clear")cancelPlacement(); message({start:"仿真开始：沿当前路线行走",pause:"已暂停",reset:"已重置机器狗与障碍位置",clear:"已清空障碍并重置"}[action]); await refresh(); }
  catch(e){message(e.message,true);}
});
function updateStatus(){
  if(!state)return;
  const names={ready:"就绪",choose_route:"待选择路线",importing:"导入场景中",tracking:"跟踪路线",braking:"减速停车",optimizing:"FOCI 正在优化",detour:"FOCI 绕障路线",waiting:"无安全路线，等待",route_failed:"FOCI 规划失败",reached:"已到达",collision:"发生接触",fallen:"机器狗跌倒"};
  $("status").textContent=names[state.mode]||state.mode;
  $("clock").textContent=state.time.toFixed(1)+" s";
  $("time").textContent=state.time.toFixed(1)+" s";
  $("replans").textContent=state.replans;
  $("obstacleCount").textContent=state.obstacles.length;
  $("routeInfo").textContent=`路线：${state.route_source} · 起点 ${xyString(state.start)} → 终点 ${xyString(state.goal)} · 途经点 ${(state.waypoints||[]).length} 个`;
  $("sceneBadge").textContent=state.scene_name.length>18?state.scene_name.slice(0,15)+"…":state.scene_name;
  $("sceneBadge").title=state.scene_name;
  $("restoreRoute").disabled=!config?.has_saved_route;
  $("statusDot").classList.toggle("running",state.running);
  $("statusDot").classList.toggle("error",["collision","fallen","route_failed"].includes(state.mode));
  $("events").innerHTML=state.events.length?state.events.slice().reverse().map(x=>`<div>${x.replaceAll("<","&lt;")}</div>`).join(""):"等待开始";
  if(Date.now()>noticeUntil){
    const tips={ready:"可选起终点与途经点，也可以使用预存路线；运行中可添加障碍。",choose_route:"请在完整地图上选择起点、终点和可选途经点。",importing:"正在上传或转换 3DGS 场景…",tracking:"正在按 FOCI 轨迹行走。",braking:"前方有碰撞风险，正在减速。",optimizing:"FOCI 正在优化并检查碰撞，机器狗暂时停车。",detour:"FOCI 绕障轨迹已通过检查，正在跟踪。",waiting:state.plan_error||"暂无安全路线，机器狗已停车等待。",route_failed:state.plan_error||"FOCI 没有找到通过检查的轨迹，请重选起终点。",reached:"已到达终点，可重置后重试。",collision:"发生障碍接触，请调整放置位置并重置。",fallen:"机器狗跌倒，请重置。"};
    $("message").textContent=tips[state.mode]||"";$("message").classList.toggle("error",["collision","fallen","route_failed"].includes(state.mode));
  }
}
async function refresh(){
  try {state=await api("/api/state");updateStatus();drawMap();draw3D();}
  catch(e){message("仿真服务连接失败："+e.message,true);}
}
async function loadScene(){
  config=await api("/api/config");state=await api("/api/state");
  fitMapView();
  zoom=Math.min(.65,Math.max(.045,1.55/Math.max(config.shape[0]*config.resolution,config.shape[1]*config.resolution)));
  const response=await fetch("/api/cloud.bin");if(!response.ok)throw Error("云点数据加载失败");
  cloud=new Float32Array(await response.arrayBuffer());
  if(gl){gl.bindBuffer(gl.ARRAY_BUFFER,cloudBuffer);gl.bufferData(gl.ARRAY_BUFFER,cloud,gl.STATIC_DRAW);}
  updateStatus();drawMap();draw3D();
}
async function init(){
  try {
    setupGL();await loadScene();
    message(`已加载 ${config.cloud_points.toLocaleString()} 个扫描高斯中心；可先选择起终点。`);
    setInterval(refresh,120);
  }catch(e){message("载入失败："+e.message,true);}
}
init();
