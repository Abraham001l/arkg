const pending = document.querySelector("[data-refresh-ms]");
if (pending) {
  window.setTimeout(() => window.location.reload(), Number(pending.dataset.refreshMs));
}

for (const form of document.querySelectorAll("form[method=post]")) {
  form.addEventListener("submit", () => {
    const button = form.querySelector("button[type=submit]");
    if (button) {
      button.disabled = true;
      button.textContent = "Submitting…";
    }
  });
}

const querySet = document.getElementById("query_set");
if (querySet) {
  querySet.addEventListener("change", () => {
    const count = document.getElementById("count");
    count.max = querySet.selectedOptions[0].dataset.count;
    count.value = count.max;
  });
}
