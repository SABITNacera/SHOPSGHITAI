/* ==========================================================================
   ShopSight AI — interactions (aucune dépendance)
   - révélation au scroll, compteurs, heatmap déterministe
   - onglets accessibles, navigation mobile, barre de progression
   ========================================================================== */

(() => {
  "use strict";

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (sel, ctx = document) => ctx.querySelector(sel);
  const $$ = (sel, ctx = document) => Array.from(ctx.querySelectorAll(sel));

  const fr = (value, decimals) =>
    new Intl.NumberFormat("fr-FR", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    }).format(value);

  /* ---------- Révélation au scroll ---------- */

  const revealEls = $$(".reveal");
  if (!reduceMotion && "IntersectionObserver" in window) {
    revealEls.forEach((el, i) => {
      el.style.transitionDelay = `${Math.min(i % 4, 3) * 70}ms`;
    });

    const revealObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          entry.target.classList.add("is-visible");
          revealObserver.unobserve(entry.target);
        });
      },
      { rootMargin: "0px 0px -10% 0px", threshold: 0.12 }
    );
    revealEls.forEach((el) => revealObserver.observe(el));
  }

  /* ---------- Compteurs ---------- */

  const counters = $$("[data-count]");
  const animateCounter = (el) => {
    const target = parseFloat(el.dataset.count);
    const decimals = parseInt(el.dataset.decimals || "0", 10);
    if (!Number.isFinite(target)) return;
    if (reduceMotion) {
      el.textContent = fr(target, decimals);
      return;
    }
    const duration = 1300;
    const start = performance.now();
    const tick = (now) => {
      const p = Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - p, 3);
      el.textContent = fr(target * eased, decimals);
      if (p < 1) requestAnimationFrame(tick);
      else el.textContent = fr(target, decimals);
    };
    el.textContent = fr(0, decimals);
    requestAnimationFrame(tick);
  };

  if ("IntersectionObserver" in window) {
    const counterObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          animateCounter(entry.target);
          counterObserver.unobserve(entry.target);
        });
      },
      { threshold: 0.6 }
    );
    counters.forEach((el) => counterObserver.observe(el));
  }

  /* ---------- Barres & graphiques : déclenchement à l'affichage ---------- */

  const chartTargets = $$(".dash, .chart-card");
  if ("IntersectionObserver" in window) {
    const chartObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          entry.target.classList.add("is-in");
          chartObserver.unobserve(entry.target);
        });
      },
      { threshold: 0.25 }
    );
    chartTargets.forEach((el) => chartObserver.observe(el));
  } else {
    chartTargets.forEach((el) => el.classList.add("is-in"));
  }

  /* Filet de sécurité : si l'observateur tarde (onglet en arrière-plan,
     prerender, navigateur qui throttle), le contenu déjà à l'écran s'affiche. */
  const revealInViewport = () => {
    revealEls.forEach((el) => {
      if (el.classList.contains("is-visible")) return;
      const rect = el.getBoundingClientRect();
      if (rect.top < window.innerHeight * 1.35 && rect.bottom > -window.innerHeight * 0.2) {
        el.classList.add("is-visible");
      }
    });
    chartTargets.forEach((el) => {
      if (el.getBoundingClientRect().top < window.innerHeight * 1.5) {
        el.classList.add("is-in");
      }
    });
  };
  window.addEventListener("load", () => window.setTimeout(revealInViewport, 700));
  if (document.visibilityState === "visible") window.setTimeout(revealInViewport, 1400);

  /* ---------- Heatmap déterministe (aucune donnée inventée : rendu illustratif) ---------- */

  const heatmap = $("[data-heatmap]");
  if (heatmap) {
    const COLS = 14;
    const ROWS = 7;
    const hotspots = [
      { x: 9.6, y: 4.1, s: 2.6, w: 1.0 },
      { x: 4.2, y: 3.4, s: 2.0, w: 0.85 },
      { x: 7.1, y: 5.9, s: 1.6, w: 0.6 },
      { x: 12.2, y: 1.6, s: 1.3, w: 0.45 },
    ];

    let seed = 20261105;
    const rand = () => {
      seed = (seed * 1103515245 + 12345) & 0x7fffffff;
      return seed / 0x7fffffff;
    };

    const frag = document.createDocumentFragment();
    for (let y = 0; y < ROWS; y++) {
      for (let x = 0; x < COLS; x++) {
        let v = 0;
        for (const h of hotspots) {
          const d2 = (x - h.x) ** 2 + (y - h.y) ** 2;
          v += h.w * Math.exp(-d2 / (2 * h.s ** 2));
        }
        v = Math.min(1, Math.max(0.03, v + (rand() - 0.5) * 0.14));

        const cell = document.createElement("span");
        const alpha = 0.06 + v * 0.82;
        cell.style.background =
          v > 0.62
            ? `rgba(201, 247, 90, ${alpha.toFixed(3)})`
            : `rgba(99, 230, 208, ${(alpha * 0.85).toFixed(3)})`;
        if (v > 0.8) cell.style.boxShadow = `0 0 12px rgba(201, 247, 90, ${(alpha * 0.5).toFixed(3)})`;
        cell.style.setProperty("--d", `${(x + y) * 14}ms`);
        frag.appendChild(cell);
      }
    }
    heatmap.appendChild(frag);
  }

  /* ---------- Onglets du dashboard (ARIA, clavier) ---------- */

  const tablist = $('[role="tablist"]');
  if (tablist) {
    const tabs = $$('[role="tab"]', tablist);
    const activate = (tab) => {
      tabs.forEach((t) => {
        const selected = t === tab;
        t.setAttribute("aria-selected", String(selected));
        t.tabIndex = selected ? 0 : -1;
        const panel = document.getElementById(t.getAttribute("aria-controls"));
        if (panel) panel.hidden = !selected;
      });
    };

    tabs.forEach((tab, index) => {
      tab.addEventListener("click", () => activate(tab));
      tab.addEventListener("keydown", (event) => {
        let next = null;
        if (event.key === "ArrowRight") next = tabs[(index + 1) % tabs.length];
        else if (event.key === "ArrowLeft") next = tabs[(index - 1 + tabs.length) % tabs.length];
        else if (event.key === "Home") next = tabs[0];
        else if (event.key === "End") next = tabs[tabs.length - 1];
        if (!next) return;
        event.preventDefault();
        activate(next);
        next.focus();
      });
    });
  }

  /* ---------- Navigation mobile ---------- */

  const header = $("#siteHeader");
  const nav = $("#nav");
  const navToggle = $("#navToggle");

  if (navToggle && nav) {
    const setOpen = (open) => {
      nav.classList.toggle("is-open", open);
      navToggle.setAttribute("aria-expanded", String(open));
      navToggle.setAttribute("aria-label", open ? "Fermer le menu" : "Ouvrir le menu");
    };

    navToggle.addEventListener("click", () => setOpen(!nav.classList.contains("is-open")));
    nav.addEventListener("click", (event) => {
      if (event.target.closest("a")) setOpen(false);
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") setOpen(false);
    });
    window.addEventListener("resize", () => {
      if (window.innerWidth > 860) setOpen(false);
    });
  }

  /* ---------- Header, progression, lien actif ---------- */

  const progressBar = $("#progressBar");
  const navLinks = $$('#nav > a[href^="#"]');
  const sections = navLinks
    .map((link) => document.querySelector(link.getAttribute("href")))
    .filter(Boolean);

  const onScroll = () => {
    const top = window.scrollY;
    header?.classList.toggle("is-scrolled", top > 16);

    if (progressBar) {
      const max = document.documentElement.scrollHeight - window.innerHeight;
      const ratio = max > 0 ? Math.min(top / max, 1) : 0;
      progressBar.style.transform = `scaleX(${ratio})`;
    }

    if (!sections.length) return;
    const marker = top + window.innerHeight * 0.32;
    let currentId = null;
    for (const section of sections) {
      if (section.offsetTop <= marker) currentId = section.id;
    }
    navLinks.forEach((link) => {
      link.classList.toggle("is-active", link.getAttribute("href") === `#${currentId}`);
    });
  };

  let ticking = false;
  window.addEventListener(
    "scroll",
    () => {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(() => {
        onScroll();
        ticking = false;
      });
    },
    { passive: true }
  );
  window.addEventListener("resize", onScroll, { passive: true });
  onScroll();
})();
