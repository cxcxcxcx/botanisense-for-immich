import { useEffect, useRef, useState } from 'react';
import { signInWithCustomToken, signOut, type User } from 'firebase/auth';
import { botanisenseAuth, BOTANISENSE_WEB_URL } from '../lib/botanisense';
import {
  fetchBotanisenseMe,
  pollBotanisenseDeviceToken,
  revokeBotanisenseIntegration,
  startBotanisenseDeviceCode,
  type BotanisenseMe,
  type DeviceCodeStart,
} from '../api/botanisense';
import { useToasts } from './ToastProvider';

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

function Leaf({ size = 28 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z" />
      <path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12" />
    </svg>
  );
}

/**
 * Signed-out Diary page: what connecting gives you, and the connect flow.
 *
 * The user approves a code on botanisense.app; we then receive a Firebase
 * custom token for *their* uid. From that point the browser has a normal
 * BotaniSense session and reads Firestore directly (owner rules).
 */
export function BotanisenseConnect() {
  const push = useToasts();
  const [flow, setFlow] = useState<DeviceCodeStart | null>(null);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Poll the device-code endpoint while the user approves on botanisense.app.
  useEffect(() => {
    if (!flow) return;
    let cancelled = false;
    let timer: number | undefined;
    const delay = Math.max(3, flow.interval || 5) * 1000;
    const tick = async () => {
      try {
        const result = await pollBotanisenseDeviceToken(flow.device_code);
        if (cancelled) return;
        if (result.status === 'approved') {
          await signInWithCustomToken(botanisenseAuth, result.customToken);
          setFlow(null);
          setError(null);
          push({ kind: 'success', message: result.email ? `Connected to BotaniSense as ${result.email}.` : 'Connected to BotaniSense.' }, 3500);
          return;
        }
      } catch (err) {
        if (cancelled) return;
        setError(errText(err));
        setFlow(null);
        return;
      }
      timer = window.setTimeout(tick, delay);
    };
    timer = window.setTimeout(tick, delay);
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, [flow, push]);

  const start = async () => {
    setStarting(true);
    setError(null);
    try {
      const next = await startBotanisenseDeviceCode();
      setFlow(next);
      window.open(`${next.verification_uri}?code=${encodeURIComponent(next.user_code)}`, '_blank', 'noopener,noreferrer');
    } catch (err) {
      setError(errText(err));
    } finally {
      setStarting(false);
    }
  };

  const points = [
    ['Your diaries, next to your library', 'Browse your BotaniSense plant diaries here, with each diary photo linked to its original in Immich.'],
    ['Find more of the same plant', 'Search your whole library for other photos of a diary plant, and add the ones you pick.'],
    ['Send photos to a diary', 'From any photo or a multi-selection: upload to BotaniSense, add to a diary, or start a new one.'],
  ];

  return (
    <section className="mx-auto mt-6 max-w-[40rem] rounded-2xl border border-line2 bg-bg-1 px-6 py-8 sm:px-10" aria-label="Connect BotaniSense">
      <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-full bg-accent/15 text-accent">
        <Leaf />
      </div>
      <h2 className="m-0 text-[20px] font-semibold text-fg">Connect your BotaniSense diary</h2>
      <p className="mt-1.5 mb-0 text-[13.5px] leading-relaxed text-fg-1">
        BotaniSense is the plant-diary app. Connecting this instance to your own account lets the two work together:
      </p>
      <ul className="mt-5 mb-0 flex list-none flex-col gap-3.5 p-0">
        {points.map(([title, body]) => (
          <li key={title} className="flex gap-3">
            <span className="mt-[7px] h-1.5 w-1.5 shrink-0 rounded-full bg-accent" aria-hidden="true" />
            <span>
              <span className="block text-[13.5px] font-medium text-fg">{title}</span>
              <span className="block text-[12.5px] leading-relaxed text-fg-1">{body}</span>
            </span>
          </li>
        ))}
      </ul>

      {error && (
        <div role="alert" className="mt-5 rounded-md border border-[#a44] bg-[#3a1414] px-3 py-2 text-[12.5px] text-red-200">
          {error}
        </div>
      )}

      {flow ? (
        <div className="mt-6 rounded-xl border border-line2 bg-bg px-4 py-4">
          <div className="text-[12.5px] text-fg-1">Confirm this code on the approval page:</div>
          <div className="my-2.5 flex flex-wrap items-center gap-3">
            <code className="rounded-md border border-line2 bg-bg-1 px-3 py-1.5 text-[1.35rem] font-bold tracking-[0.2em] text-fg">{flow.user_code}</code>
            <a className="text-[12.5px] text-accent underline" href={`${flow.verification_uri}?code=${encodeURIComponent(flow.user_code)}`} target="_blank" rel="noreferrer">
              Open the approval page
            </a>
          </div>
          <div className="flex items-center gap-2 text-[12.5px] text-fg-2">
            <span className="inline-block h-2 w-2 animate-pulse rounded-full bg-accent" />
            Waiting for approval…
            <button type="button" className="ml-2 rounded border border-line2 px-2 py-0.5 text-[12px] text-fg-1 hover:border-accent" onClick={() => setFlow(null)}>
              Cancel
            </button>
          </div>
        </div>
      ) : (
        <div className="mt-7 flex flex-wrap items-center gap-x-4 gap-y-2">
          <button
            type="button"
            disabled={starting}
            className="rounded-lg bg-accent-dark px-4 py-2 text-[14px] font-medium text-white hover:bg-accent-hover disabled:opacity-50"
            onClick={start}
          >
            {starting ? 'Starting…' : 'Connect BotaniSense'}
          </button>
          <a className="text-[12.5px] text-fg-1 underline hover:text-fg" href={BOTANISENSE_WEB_URL} target="_blank" rel="noreferrer">
            What is BotaniSense?
          </a>
        </div>
      )}
      <p className="mt-4 mb-0 text-[11.5px] text-fg-2">
        You sign in on botanisense.app; this instance never sees your password. Nothing is uploaded until you add a photo.
      </p>
    </section>
  );
}

/** Signed-in account chip with a small menu (open the app, disconnect). */
export function BotanisenseAccountMenu({ user }: { user: User }) {
  const push = useToasts();
  const [open, setOpen] = useState(false);
  const [me, setMe] = useState<BotanisenseMe | null>(null);
  const [disconnecting, setDisconnecting] = useState(false);
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetchBotanisenseMe(user)
      .then(r => !cancelled && setMe(r))
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [user]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false);
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const disconnect = async () => {
    setDisconnecting(true);
    try {
      await revokeBotanisenseIntegration(user);
    } catch (err) {
      // A revoked/expired token must not trap the user in a connected UI.
      push({ kind: 'error', message: `Could not revoke on the server: ${errText(err)}. Signing out locally.` }, 5000);
    } finally {
      await signOut(botanisenseAuth);
      setDisconnecting(false);
      setOpen(false);
    }
  };

  const name = user.displayName || user.email || 'BotaniSense user';
  const initial = name.trim().charAt(0).toUpperCase() || '•';
  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        onClick={() => setOpen(v => !v)}
        aria-expanded={open}
        aria-haspopup="menu"
        className="flex h-9 items-center gap-2 rounded-full border border-line2 py-0 pr-3 pl-1 text-[12.5px] text-fg-1 hover:border-accent hover:text-fg"
      >
        {user.photoURL ? (
          <img src={user.photoURL} alt="" className="h-7 w-7 rounded-full object-cover" referrerPolicy="no-referrer" />
        ) : (
          <span className="flex h-7 w-7 items-center justify-center rounded-full bg-accent/20 text-[12px] font-semibold text-accent">{initial}</span>
        )}
        <span className="hidden max-w-[12rem] truncate sm:inline">{user.email || name}</span>
        <span className="h-1.5 w-1.5 rounded-full bg-accent" title="Connected" />
      </button>
      {open && (
        <div role="menu" className="absolute right-0 z-30 mt-1.5 w-64 rounded-xl border border-line2 bg-bg-1 p-1.5 text-[12.5px] shadow-xl">
          <div className="px-2.5 py-2">
            <div className="truncate font-medium text-fg">{name}</div>
            <div className="truncate text-[11.5px] text-fg-2">
              Connected{me?.grant ? ` · ${me.grant.importedPhotos} photos sent from here` : ''}
            </div>
          </div>
          <a role="menuitem" href={`${BOTANISENSE_WEB_URL}/tabs`} target="_blank" rel="noreferrer" className="block rounded-md px-2.5 py-1.5 text-fg-1 no-underline hover:bg-bg-2 hover:text-fg">
            Open BotaniSense ↗
          </a>
          <button role="menuitem" type="button" disabled={disconnecting} onClick={disconnect} className="block w-full rounded-md px-2.5 py-1.5 text-left text-red-300 hover:bg-[#3a1414] disabled:opacity-50">
            {disconnecting ? 'Disconnecting…' : 'Disconnect this instance'}
          </button>
        </div>
      )}
    </div>
  );
}
