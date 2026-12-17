// Add the private catalog only to this page. Retain handbook tactics where available.
for (const [key, item] of Object.entries(window.STSLocal || {})) {
  const prior = STSRefs.entries[key];
  const zh = {...prior?.zh, cat:item.kind==='card'?'卡牌':'遗物',
              title:item.zh.name+'（'+item.en.name+'）', desc:item.zh.effect};
  STSRefs.entries[key] = {...prior, type:'game', kind:item.kind, zh};
}
const refName = key => STSRefs.entries[key] ? STSRefs.label(key,'zh') : key;
const refOption = key => refName(key)===key ? key : refName(key)+' · '+key;
function ref(key) {
  return '<span class="ref" data-keep-label data-sts="'+key+'">'+
         STSRefs.thumbnail(key)+refName(key)+'</span>';
}
function bindPoint(point,key,detail) {
  point.setAttribute('aria-label',refOption(key)+' · '+detail);
  point.setAttribute('data-keep-label','');
  STSRefs.bind(point,key);
  if (!point.dataset.sts) {
    const title=document.createElementNS('http://www.w3.org/2000/svg','title');
    title.textContent=point.getAttribute('aria-label');
    point.append(title);
    return;
  }
  for (const event of ['mouseenter','focus','click']) {
    point.addEventListener(event,()=>{
      const tip=document.getElementById('sts-ref-tip');
      tip.querySelector('small').textContent+=' · '+detail;
    });
  }
}
