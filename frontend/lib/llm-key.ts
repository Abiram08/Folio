"use client";

import { useSyncExternalStore } from "react";

/**
 * A visitor's own Anthropic API key. It lives only in this browser's localStorage and is sent
 * with each question; the servers use it for that request and never store it.
 */
const STORAGE_KEY = "folio:anthropic-key";
const CHANGE_EVENT = "folio:anthropic-key-change";
export const KEY_PATTERN = /^sk-ant-[A-Za-z0-9_-]{20,200}$/;

export function getLlmKey(): string {
  if (typeof window === "undefined") {
    return "";
  }
  try {
    return window.localStorage.getItem(STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

export function setLlmKey(key: string) {
  const value = key.trim();
  try {
    if (value) {
      window.localStorage.setItem(STORAGE_KEY, value);
    } else {
      window.localStorage.removeItem(STORAGE_KEY);
    }
  } catch {
    /* storage blocked: the key just isn't remembered */
  }
  window.dispatchEvent(new Event(CHANGE_EVENT));
}

function subscribe(onChange: () => void) {
  const onStorage = (e: StorageEvent) => {
    if (e.key === STORAGE_KEY) {
      onChange();
    }
  };
  window.addEventListener(CHANGE_EVENT, onChange);
  window.addEventListener("storage", onStorage);
  return () => {
    window.removeEventListener(CHANGE_EVENT, onChange);
    window.removeEventListener("storage", onStorage);
  };
}

export function useLlmKey(): string {
  return useSyncExternalStore(subscribe, getLlmKey, () => "");
}

/** "sk-ant-api03-…AbCd": enough to recognise a key without showing it. */
export function maskKey(key: string) {
  return key.length > 16 ? `${key.slice(0, 12)}…${key.slice(-4)}` : "•••";
}
