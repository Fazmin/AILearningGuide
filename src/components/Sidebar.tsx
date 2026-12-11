import { ChevronDown, Github, Home, Moon, Settings, Sun, Waypoints } from "lucide-react";
import { useEffect, useState } from "react";
import { fallbackModuleIcon, moduleIcons } from "./module-icons";
import { moduleGroups } from "@app/modules/groups";
import { modulesInGroup } from "@app/modules/registry";
import { useAppStore } from "@app/store/app-store";
import { version } from "../../package.json";

const DRAWER_MEDIA_QUERY = "(max-width: 680px)";

function isDrawerViewport() {
  return typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia(DRAWER_MEDIA_QUERY).matches
    : false;
}

function ProgressRing({ current, total }: { current: number; total: number }) {
  const percent = total ? current / total : 0;
  const circumference = 2 * Math.PI * 8;
  return (
    <span className="progress-ring" aria-label={`${current} of ${total} complete`}>
      <svg viewBox="0 0 20 20" aria-hidden="true">
        <circle cx="10" cy="10" r="8" />
        <circle
          cx="10"
          cy="10"
          r="8"
          style={{ strokeDasharray: circumference, strokeDashoffset: circumference * (1 - percent) }}
        />
      </svg>
      {current === total && total > 0 ? <span>✓</span> : null}
    </span>
  );
}

export function Sidebar() {
  const {
    sidebarCollapsed,
    toggleSidebar,
    view,
    activeModuleId,
    progress,
    setView,
    openModule,
    openConnections,
    theme,
    setTheme,
    provider,
    localModelReady,
  } = useAppStore();
  const [closedGroups, setClosedGroups] = useState<Record<string, boolean>>({});

  const modelReady = localModelReady || provider !== "none";
  const nextTheme = theme === "dark" ? "light" : "dark";

  const closeIfDrawer = () => {
    if (!sidebarCollapsed && isDrawerViewport()) toggleSidebar();
  };

  useEffect(() => {
    if (sidebarCollapsed) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && isDrawerViewport()) {
        event.stopPropagation();
        toggleSidebar();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [sidebarCollapsed, toggleSidebar]);

  return (
    <>
      {!sidebarCollapsed && (
        <div
          className="sidebar-scrim"
          aria-hidden="true"
          onClick={toggleSidebar}
        />
      )}
      <aside className={`sidebar ${sidebarCollapsed ? "sidebar--collapsed" : ""}`}>
        <nav className="sidebar__nav" aria-label="Learning modules">
          <button
            type="button"
            className={`sidebar-home ${view === "home" ? "is-active" : ""}`}
            aria-label="Learning map"
            data-tooltip={sidebarCollapsed ? "Learning map" : undefined}
            data-tooltip-side="right"
            onClick={() => {
              setView("home");
              closeIfDrawer();
            }}
          >
            <Home />
            {!sidebarCollapsed && <span>Learning map</span>}
          </button>

          <button
            type="button"
            className={`sidebar-home ${view === "connections" ? "is-active" : ""}`}
            aria-label="Connections"
            data-tooltip={sidebarCollapsed ? "Connections" : undefined}
            data-tooltip-side="right"
            onClick={() => {
              openConnections();
              closeIfDrawer();
            }}
          >
            <Waypoints />
            {!sidebarCollapsed && <span>Connections</span>}
          </button>

          <div className="module-groups">
            {moduleGroups.map((group) => {
              const groupModules = modulesInGroup(group.id);
              const complete = groupModules.filter((module) => progress[module.id]?.completed).length;
              const isClosed = closedGroups[group.id];

              return (
                <section className="module-group" key={group.id}>
                  <button
                    type="button"
                    className="module-group__heading"
                    aria-expanded={!isClosed}
                    onClick={() => setClosedGroups((value) => ({ ...value, [group.id]: !value[group.id] }))}
                  >
                    <ProgressRing current={complete} total={groupModules.length} />
                    {!sidebarCollapsed && (
                      <>
                        <span><strong>{group.title}</strong><small>{complete}/{groupModules.length} complete</small></span>
                        <ChevronDown className={isClosed ? "is-closed" : ""} />
                      </>
                    )}
                  </button>
                  {!isClosed && (
                    <div className="module-list">
                      {groupModules.map((module) => {
                        const ModuleIcon = moduleIcons[module.icon] ?? fallbackModuleIcon;
                        const isActive = view === "module" && module.id === activeModuleId;
                        const isComplete = Boolean(progress[module.id]?.completed);
                        const isVisited = Boolean(progress[module.id]?.visited) && !isComplete;
                        return (
                          <button
                            type="button"
                            key={module.id}
                            aria-current={isActive ? "page" : undefined}
                            className={`module-link ${isActive ? "is-active" : ""} ${isComplete ? "is-complete" : ""} ${isVisited ? "is-visited" : ""}`}
                            style={{ "--module-accent": module.accent } as React.CSSProperties}
                            onClick={() => {
                              openModule(module.id);
                              closeIfDrawer();
                            }}
                            data-tooltip={sidebarCollapsed ? module.title : undefined}
                            data-tooltip-side="right"
                          >
                            <span className="module-number">{String(module.order).padStart(2, "0")}</span>
                            <ModuleIcon />
                            {!sidebarCollapsed && <span>{module.title}</span>}
                            {!sidebarCollapsed && isComplete && <i>✓</i>}
                            {!sidebarCollapsed && isVisited && <i className="module-link__progress" aria-hidden="true" />}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </section>
              );
            })}
          </div>
        </nav>

        <div className="sidebar__footer">
          <button
            type="button"
            className="footer-action"
            data-tooltip={sidebarCollapsed ? `${nextTheme === "dark" ? "Dark" : "Light"} theme` : undefined}
            data-tooltip-side="right"
            onClick={() => setTheme(nextTheme)}
          >
            {theme === "dark" ? <Sun /> : <Moon />}
            {!sidebarCollapsed && <span>{theme === "dark" ? "Light theme" : "Dark theme"}</span>}
          </button>
          <button
            type="button"
            className={`footer-action ${view === "settings" ? "is-active" : ""}`}
            data-tooltip={sidebarCollapsed ? "Settings" : undefined}
            data-tooltip-side="right"
            onClick={() => {
              setView("settings");
              closeIfDrawer();
            }}
          >
            <Settings />
            {!sidebarCollapsed && <span>Settings</span>}
          </button>
          <a
            className="footer-action"
            href="https://github.com/Fazmin/AILearningGuide"
            target="_blank"
            rel="noreferrer"
            aria-label="View the source on GitHub"
            data-tooltip={sidebarCollapsed ? "GitHub" : undefined}
            data-tooltip-side="right"
          >
            <Github />
            {!sidebarCollapsed && <span>GitHub</span>}
          </a>
          <div className="model-status" title={modelReady ? "AI guide ready" : "Optional AI guide not configured"}>
            <i className={modelReady ? "is-ready" : ""} />
            {!sidebarCollapsed && <span>{modelReady ? "AI guide ready" : "Offline lessons"}</span>}
            {!sidebarCollapsed && <small>v{version}</small>}
          </div>
        </div>
      </aside>
    </>
  );
}
