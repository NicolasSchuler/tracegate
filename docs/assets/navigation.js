// Keep Zensical's checkbox for the drawer and give the compact menu a keyboard button.
const sidebar = document.querySelector(".md-sidebar--secondary");
const toggle = sidebar?.querySelector("#__toc");
const label = sidebar?.querySelector(".md-sidebar-button");
if (toggle && label) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = label.className;
  button.setAttribute("aria-label", "On this page");
  label.replaceWith(button);

  const update = () => button.setAttribute("aria-expanded", String(toggle.checked));
  update();
  button.addEventListener("click", () => toggle.click());
  toggle.addEventListener("change", update);

  document.addEventListener("click", (event) => {
    if (
      toggle.checked &&
      event.target instanceof Element &&
      event.target.closest(".md-sidebar--secondary a")
    ) {
      toggle.click();
    }
    // The theme clears the checkbox on outside clicks without firing "change".
    update();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && toggle.checked && button.offsetWidth) {
      toggle.click();
      button.focus();
    }
  });
}
