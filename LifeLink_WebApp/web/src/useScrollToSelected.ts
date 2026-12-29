import { useEffect } from "react";

/** Touchless users cannot scroll, so bring the selected item into view when it changes. */
export function useScrollToSelected(selector: string, selection: unknown) {
  useEffect(() => {
    document.querySelector(selector)?.scrollIntoView({ block: "nearest", behavior: "instant" });
  }, [selector, selection]);
}
