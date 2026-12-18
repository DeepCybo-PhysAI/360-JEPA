const movingPanels = new Map();
const taskClocks = new Map();
function followClock(item) {
  item.slider.value = (50 + 38 * Math.sin(item.clock.phase)).toFixed(1);
  item.update();
}
const visiblePanels = new Set();
const sliderMotion = matchMedia("(prefers-reduced-motion: reduce)");
let sweepTimer;
function updateSweep(){
  clearInterval(sweepTimer);
  if(!visiblePanels.size || document.hidden || sliderMotion.matches)return;
  let last=performance.now();
  sweepTimer=setInterval(()=>{
    const now=performance.now(),dt=Math.min(100,now-last);
    last=now;
    const activeClocks = new Set();
    for(const panel of visiblePanels) activeClocks.add(movingPanels.get(panel).clock);
    for(const clock of activeClocks) clock.phase += dt * Math.PI / 6000;
    for(const panel of visiblePanels){
      const item=movingPanels.get(panel);
      if (!item.paused) followClock(item);
    }
  },40);
}
const sweepObserver=new IntersectionObserver(entries=>{
  for(const entry of entries){
    if(entry.isIntersecting && movingPanels.has(entry.target))visiblePanels.add(entry.target);
    else visiblePanels.delete(entry.target);
  }
  updateSweep();
});
document.addEventListener("visibilitychange",updateSweep);
sliderMotion.addEventListener("change",updateSweep);
function loadComparisonImage(select) {
  const card = select.closest(".comparison-case");
  const image = card.querySelector('[data-view="' + select.dataset.side + '"]');
  if (image.getAttribute("src") !== select.value) image.src = select.value;
  const label = select.selectedOptions[0].textContent;
  const description = label === "GT" ? "Ground truth" : label === "Pseudo-GT" ? "Teacher reference" : label.startsWith("Input") ? label : label + " prediction";
  image.alt = description + " · " + card.closest("section").querySelector("h3").textContent;
}
const comparisonLoader = new IntersectionObserver(entries => {
  for (const entry of entries) {
    if (!entry.isIntersecting) continue;
    entry.target.querySelectorAll("select[data-side]").forEach(loadComparisonImage);
    comparisonLoader.unobserve(entry.target);
  }
}, {rootMargin: "320px 0px"});
for (const card of document.querySelectorAll(".comparison-case")) {
  const panel = card.querySelector(".vertical-wipe");
  comparisonLoader.observe(card);
  for (const select of card.querySelectorAll("select[data-side]")) {
    select.addEventListener("change", () => loadComparisonImage(select));
  }
  const slider = panel.querySelector("input");
  const moveDivider = () => panel.style.setProperty("--split", slider.value + "%");
  const group = card.closest(".comparison-list");
  if (!taskClocks.has(group)) taskClocks.set(group, {phase:0});
  const state = {slider, update:moveDivider, clock:taskClocks.get(group), paused:false};
  movingPanels.set(panel,state);
  sweepObserver.observe(panel);
  function stopSweep(){
    state.paused = true;
  }
  slider.addEventListener("input",()=>{stopSweep();moveDivider();});
  let dragging = null;
  const moveToPointer = (event) => {
    const bounds = panel.getBoundingClientRect();
    const fraction = Math.min(1, Math.max(0, (event.clientX - bounds.left) / bounds.width));
    slider.value = (fraction * 100).toFixed(1);
    moveDivider();
  };
  slider.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    stopSweep();
    event.preventDefault();
    slider.focus({preventScroll: true});
    dragging = event.pointerId;
    slider.setPointerCapture(dragging);
    moveToPointer(event);
  });
  slider.addEventListener("pointermove", (event) => {
    if (event.pointerId === dragging) moveToPointer(event);
  });
  slider.addEventListener("pointerup", (event) => {
    if (event.pointerId === dragging) moveToPointer(event);
    if (slider.hasPointerCapture(event.pointerId)) slider.releasePointerCapture(event.pointerId);
  });
  slider.addEventListener("lostpointercapture", () => { dragging = null; });
  moveDivider();
}

function resumeOtherDividers(event) {
  for (const [panel, item] of movingPanels) {
    if (!item.paused || panel.contains(event.target)) continue;
    item.paused = false;
    if (!sliderMotion.matches) followClock(item);
  }
}
document.addEventListener("pointerdown", resumeOtherDividers, true);
document.addEventListener("click", resumeOtherDividers);
