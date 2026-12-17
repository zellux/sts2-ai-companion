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

function auditNote(source,target) {
  const audit=window.preferenceAudit;
  const r=audit?.results.find(x=>x.source===source && x.target===target);
  if (!r) return '';
  const fmt=(v,n=3)=>(v>0?'+':'')+v.toFixed(n);
  const pp=v=>fmt(100*v.mean,2)+' 个百分点';
  const notes=['另测 '+audit.contexts_per_pair+' 个构造局面，固定候选牌身份。'];
  if (r.matched) {
    const orig=audit.original_eight;
    if(source==='Cinder' && target==='EvilEye'){
      notes.push('原 8 局面，余烬替换其他两费攻击牌时，邪眼相对跳过的对数赔率变化为 '+fmt(orig.fixed_offer.mean)+'。扣掉整体偏好后为 '+fmt(orig.after_centering.mean)+'，再对两端做置换对照得 '+fmt(orig.atlas.mean)+'。');
    }
    notes.push('同类同费替换后，选牌相对跳过的对数赔率变化为 '+fmt(r.matched.log_odds.mean)+'，再扣除同类同费候选的平均变化为 '+fmt(r.matched.specificity.mean,4)+'。');
  }
  notes.push('相较于没有'+refName(source)+'，模型给'+refName(target)+'的平均概率变化为 '+pp(r.absent.probability)+'。');
  if(r.with_upgrades) notes.push('上面仅改变遗物身份。补上所有候选能力牌的升级后，平均概率变化为 '+pp(r.with_upgrades.probability)+'，贪心选中次数净增 '+(r.with_upgrades.greedy.positive-r.with_upgrades.greedy.negative)+' 次。');
  return notes.join(' ');
}
