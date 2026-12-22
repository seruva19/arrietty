// Accessing the storage property itself can throw in a restricted frame.
export function readLocalItem(key: string, storage?: Pick<Storage, "getItem">): string | null {
  try {
    return (storage ?? window.localStorage).getItem(key);
  } catch {
    return null;
  }
}

export function writeLocalItem(key: string, value: string, storage?: Pick<Storage, "setItem">): boolean {
  try {
    (storage ?? window.localStorage).setItem(key, value);
    return true;
  } catch {
    return false;
  }
}
