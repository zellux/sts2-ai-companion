const article = byId('story'), nav = byId('contents'), menu = byId('menu');
const heads = [...article.querySelectorAll('h2')];
const links = [...nav.querySelectorAll('a:not(.home)')];
const sections = heads.map((heading,i)=>{
  const section = document.createElement('section');
  heading.before(section);
  while(section.nextElementSibling && section.nextElementSibling !== heads[i+1])
    section.append(section.nextElementSibling);
  for(const sub of section.querySelectorAll('h3')){
    const a = document.createElement('a');
    a.href = '#' + sub.id;
    a.textContent = sub.textContent;
    a.className = 'minor';
    a.hidden = true;
    nav.insertBefore(a, links[i+1] || byId('mode'));
  }
  return section;
});
const pager = document.createElement('div');
pager.className='paging';
article.append(pager);
let single = false, current = -1;

function drawer(open){
  nav.classList.toggle('open', open);
  menu.setAttribute('aria-expanded',String(open));
  byId('shade').hidden = !open;
  if(open) nav.querySelector('a[aria-current]')?.scrollIntoView({block:'nearest'});
}

function update(){
  const i = sections.findLastIndex(s=>!s.hidden && s.getBoundingClientRect().top <= 135);
  const index = Math.max(0,i);
  if(current !== index){
    current = index;
    byId('where').textContent = heads[current].textContent;
    links.forEach((a,n)=>{
      if(n===current) a.setAttribute('aria-current','location');
      else a.removeAttribute('aria-current');
      for(let b=a.nextElementSibling;b?.classList.contains('minor');b=b.nextElementSibling)
        b.hidden=n!==current;
    });
    if(nav.getBoundingClientRect().width && !menu.offsetWidth)
      nav.scrollTop = Math.max(0,links[current].offsetTop - 125);
  }
  const total = document.documentElement.scrollHeight-innerHeight;
  byId('progress').style.width = Math.min(100,100*scrollY/Math.max(1,total))+'%';
}

function render(target){
  const i=Math.max(0,sections.findIndex(s=>s.contains(target)));
  sections.forEach((s,n)=>s.hidden=single && i!==n);
  for(const item of article.children){
    if(item===sections[0]) break;
    item.hidden=single && i>0;
  }
  pager.replaceChildren();
  if(single){
    for(const n of [i-1,i+1]){
      const a=document.createElement('a');
      a.href=heads[n]?'#'+heads[n].id:'#story';
      a.textContent=heads[n]?(n<i?'← ':'')+heads[n].textContent+(n>i?' →':''):'回到开头';
      pager.append(a);
    }
  }else{
    const a=document.createElement('a');
    a.href='#story'; a.textContent='回到开头 ↑';
    pager.append(a);
  }
  byId('mode').textContent=single?'连续阅读':'分章阅读';
  drawer(false);
  if(target===article) window.scrollTo(0,0);
  else target.scrollIntoView({block:'start'});
  update();
}

function follow(){
  const el=byId(location.hash.slice(1));
  render(el && article.contains(el)?el:article);
}
menu.onclick=()=>drawer(!nav.classList.contains('open'));
byId('shade').onclick=()=>drawer(false);
document.addEventListener('keydown',e=>{
  if(e.key==='Escape' && nav.classList.contains('open')){drawer(false);menu.focus()}
});
document.addEventListener('click',e=>{
  const a=e.target.closest('a[href^="#"]');
  if(!a || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  e.preventDefault();
  if(location.hash!==a.hash) history.pushState(null,'',a.hash);
  follow();
});
byId('mode').hidden=false;
byId('mode').onclick=()=>{
  single=!single;
  const target=current===0 && scrollY<100?article:heads[current];
  history.replaceState(null,'','#'+target.id);
  render(target);
};
window.addEventListener('hashchange',follow);
window.addEventListener('scroll',update,{passive:true});
window.addEventListener('resize',()=>{drawer(false);update()});
setupLab();
document.body.classList.add('ready');
follow();
