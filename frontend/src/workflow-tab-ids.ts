function encodedTabId(tabId: string): string {
  return Array.from(tabId, (character) => character.codePointAt(0)!.toString(16)).join("-");
}

export function workflowTabElementId(prefix: string, tabId: string): string {
  return `${prefix}-tab-${encodedTabId(tabId)}`;
}

export function workflowPanelElementId(prefix: string, tabId: string): string {
  return `${prefix}-panel-${encodedTabId(tabId)}`;
}
