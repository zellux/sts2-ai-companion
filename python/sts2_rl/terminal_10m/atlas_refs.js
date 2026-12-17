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
  point.dataset.detail=detail;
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

// Keep touch details outside the DOM replaced when the chart selection changes.
const touchRefs = matchMedia('(hover:none), (pointer:coarse)');
const sheet = document.createElement('dialog');
sheet.id='ref-sheet';
sheet.setAttribute('aria-label','效果详情');
sheet.innerHTML='<form method="dialog"><b></b><button>关闭</button></form><section></section>';
document.body.append(sheet);
sheet.onclick=e=>{if(e.target===sheet) sheet.close()};
function showEffects(keys, heading='效果详情') {
  if (!touchRefs.matches || !sheet.showModal) return;
  const section=sheet.querySelector('section');
  section.replaceChildren();
  for (const key of keys) {
    const entry=STSRefs.entries[key]?.zh;
    if (!entry) continue;
    const item=document.createElement('article');
    item.innerHTML=STSRefs.thumbnail(key)+'<strong></strong><p></p>';
    item.querySelector('strong').textContent=entry.title;
    item.querySelector('p').textContent=window.STSLocal?.[key]?.zh.effect || entry.desc;
    section.append(item);
  }
  if (!section.childElementCount) return;
  sheet.querySelector('b').textContent=heading;
  sheet.showModal();
  sheet.scrollTop=0;
}
document.addEventListener('click',event=>{
  if (!touchRefs.matches) return;
  const el=event.target.closest('[data-sts],button.near');
  const entity=el?.matches('[data-sts]') ? el : el?.querySelector('[data-sts]');
  if (entity) showEffects([entity.dataset.sts],entity.dataset.detail);
},true);
