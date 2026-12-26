// Execute the embedded plot code for every available selector combination.
const h=require('fs').readFileSync('results_fixed/report.html','utf8')
const els=Object.fromEntries(['scene','seed','baseline','mode','stress','legend','chart','episode','tip'].map(k=>[k,{}]))
const document={getElementById:k=>els[k]}
Object.assign(els.scene,{value:'20_fixed'})
els.mode.value='err'
els.stress.value='base'
els.seed.value='12014'
try {
 eval(h.split('<script>')[1].split('</script>')[0]+`
 let count=0
 for (const s of Object.values(data)){
   const r=s.row
   for (const m of ['err','path']){
     el('scene').value=r.goal+'_'+r.profile
     el('seed').value=r.seed
     el('mode').value=m
     el('stress').value=r.stress
     el('baseline').checked=['A','H'].includes(r.group)
     draw()
     if(!el('chart').innerHTML.includes('polyline')||/NaN|undefined/.test(el('chart').innerHTML+el('episode').innerHTML)||!el('episode').innerHTML.includes(names[r.group]))throw Error(r.case)
     count++
   }
 }
 console.log(count,'chart checks passed')
 `)
} catch (e) { console.error(e.message); process.exit(1) }
