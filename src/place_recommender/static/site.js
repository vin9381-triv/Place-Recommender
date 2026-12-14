const form = document.querySelector("#search");
const status = document.querySelector("#search-status");
form?.addEventListener("submit", () => {
  status.textContent = "Searching…";
});
window.addEventListener("pageshow", () => {
  if (status) status.textContent = "";
});
