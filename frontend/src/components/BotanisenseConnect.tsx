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
import { DiaryPreview } from './DiaryPreview';
import { useToasts } from './ToastProvider';

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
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
    ['Your diaries, next to your library', 'Each diary photo links to its original in Immich.'],
    ['Find more of the same plant', 'Search the whole library for a diary plant, and add the photos you pick.'],
    ['Send photos to a diary', 'Add one photo or many to a diary, or start a new one with them.'],
  ];

  return (
    <section className="mx-auto grid max-w-[1180px] items-center gap-x-16 gap-y-10 px-4 pt-8 pb-10 sm:px-8 lg:min-h-[calc(100dvh-9rem)] lg:grid-cols-[minmax(0,1fr)_minmax(0,0.95fr)]" aria-label="Connect BotaniSense">
      <div>
      <h1 className="page-title">Follow a plant through the years</h1>
      <p className="mt-4 mb-0 max-w-[50ch] text-[16px] leading-relaxed text-fg-0">
        BotaniSense is a plant diary app. Connect your account, and the photos already in this library can fill its pages.
      </p>
      <dl className="mt-7 mb-0 flex max-w-[52ch] flex-col gap-4">
        {points.map(([title, body]) => (
          <div key={title}>
            <dt className="text-[14.5px] font-semibold text-fg">{title}</dt>
            <dd className="m-0 mt-0.5 text-[14px] leading-relaxed text-fg-1">{body}</dd>
          </div>
        ))}
      </dl>

      {error && (
        <div role="alert" className="mt-5 rounded-md border border-score-red/60 bg-score-red/10 px-3 py-2 text-[12.5px] text-score-red">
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
            className="rounded-full bg-accent-dark px-6 py-3 text-[15px] font-medium text-white hover:bg-accent-hover disabled:opacity-50"
            onClick={start}
          >
            {starting ? 'Starting…' : 'Connect BotaniSense'}
          </button>
          <a className="text-[12.5px] text-fg-1 underline hover:text-fg" href={BOTANISENSE_WEB_URL} target="_blank" rel="noreferrer">
            What is BotaniSense?
          </a>
        </div>
      )}
      <p className="mt-5 mb-0 max-w-[52ch] text-[12.5px] leading-relaxed text-fg-1">
        You sign in on botanisense.app; this instance never sees your password. Nothing is uploaded until you add a photo; then a copy of it goes to your account, with its date and location.
      </p>
      </div>
      <DiaryPreview />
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
    <div ref={ref} className="relative shrink-0">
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
          <button role="menuitem" type="button" disabled={disconnecting} onClick={disconnect} className="block w-full rounded-md px-2.5 py-1.5 text-left text-score-red hover:bg-score-red/10 disabled:opacity-50">
            {disconnecting ? 'Disconnecting…' : 'Disconnect this instance'}
          </button>
        </div>
      )}
    </div>
  );
}
