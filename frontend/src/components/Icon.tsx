/**
 * Inline icon set.
 *
 * Bundled as components rather than pulled from an icon package: the app uses
 * ~20 icons, and inlining them removes a runtime dependency and any icon-font
 * flash. All of them inherit `currentColor` and size from the `.icon` classes.
 */

import type { SVGProps } from 'react';

export type IconName =
  | 'upload'
  | 'scan'
  | 'spine'
  | 'knee'
  | 'chart'
  | 'history'
  | 'model'
  | 'check'
  | 'alert'
  | 'info'
  | 'warning'
  | 'close'
  | 'download'
  | 'trash'
  | 'eye'
  | 'layers'
  | 'clock'
  | 'cpu'
  | 'arrow-right'
  | 'refresh'
  | 'sparkle'
  | 'image';

const PATHS: Record<IconName, JSX.Element> = {
  upload: (
    <>
      <path d="M12 16V4m0 0L8 8m4-4 4 4" />
      <path d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
    </>
  ),
  scan: (
    <>
      <path d="M3 8V5a2 2 0 0 1 2-2h3M21 8V5a2 2 0 0 0-2-2h-3M3 16v3a2 2 0 0 0 2 2h3M21 16v3a2 2 0 0 1-2 2h-3" />
      <path d="M3 12h18" />
    </>
  ),
  spine: (
    <>
      <path d="M12 3c-1.7 0-2.8 1-2.8 2.1 0 1.2 1.3 1.7 1.3 2.8 0 1.2-1.6 1.5-1.6 2.8s1.6 1.6 1.6 2.8c0 1.2-1.4 1.6-1.4 2.8S10.4 19 12 19s3-1.1 3-2.4-1.4-1.6-1.4-2.8c0-1.2 1.6-1.5 1.6-2.8s-1.6-1.6-1.6-2.8c0-1.1 1.3-1.6 1.3-2.8C14.8 4 13.7 3 12 3Z" />
      <path d="M12 19v2" />
    </>
  ),
  knee: (
    <>
      <path d="M9 3v5.5a3.5 3.5 0 0 0 1.2 2.6l1.6 1.4A3.5 3.5 0 0 1 13 15.2V21" />
      <path d="M15 3v4.2a3 3 0 0 1-.9 2.1L12 11.5" />
      <circle cx="12" cy="12" r="9" />
    </>
  ),
  chart: (
    <>
      <path d="M3 3v16a2 2 0 0 0 2 2h16" />
      <path d="M7 15l3.5-4 3 2.5L20 7" />
    </>
  ),
  history: (
    <>
      <path d="M3 12a9 9 0 1 0 2.6-6.4" />
      <path d="M3 4v4h4" />
      <path d="M12 8v4.5l3 1.8" />
    </>
  ),
  model: (
    <>
      <circle cx="12" cy="5" r="2.2" />
      <circle cx="5.5" cy="17" r="2.2" />
      <circle cx="18.5" cy="17" r="2.2" />
      <path d="M10.4 6.8 7 14.9M13.6 6.8 17 14.9M7.7 17h8.6" />
    </>
  ),
  check: <path d="m4.5 12.5 5 5 10-11" />,
  alert: (
    <>
      <path d="M12 3.5 2.6 19.2A1 1 0 0 0 3.5 20.7h17a1 1 0 0 0 .9-1.5L12 3.5Z" />
      <path d="M12 9.5v4.2M12 17.2h.01" />
    </>
  ),
  info: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 11v5M12 8h.01" />
    </>
  ),
  warning: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7.5v5.2M12 16.4h.01" />
    </>
  ),
  close: <path d="M6 6l12 12M18 6 6 18" />,
  download: (
    <>
      <path d="M12 3v12m0 0 4-4m-4 4-4-4" />
      <path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2" />
    </>
  ),
  trash: (
    <>
      <path d="M4 7h16M10 7V5a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v2" />
      <path d="M6 7l1 13a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1l1-13" />
      <path d="M10 11v6M14 11v6" />
    </>
  ),
  eye: (
    <>
      <path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12Z" />
      <circle cx="12" cy="12" r="3" />
    </>
  ),
  layers: (
    <>
      <path d="m12 3 9 5-9 5-9-5 9-5Z" />
      <path d="m3 13 9 5 9-5" />
    </>
  ),
  clock: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7v5.2l3.2 1.9" />
    </>
  ),
  cpu: (
    <>
      <rect x="6" y="6" width="12" height="12" rx="2" />
      <path d="M10 10h4v4h-4z" />
      <path d="M9 3v3M15 3v3M9 18v3M15 18v3M3 9h3M3 15h3M18 9h3M18 15h3" />
    </>
  ),
  'arrow-right': <path d="M4 12h15m0 0-5.5-5.5M19 12l-5.5 5.5" />,
  refresh: (
    <>
      <path d="M20 12a8 8 0 1 1-2.3-5.6" />
      <path d="M20 4v4.5h-4.5" />
    </>
  ),
  sparkle: (
    <>
      <path d="M12 3.5 13.8 9l5.5 1.8-5.5 1.8L12 18l-1.8-5.4L4.7 10.8 10.2 9 12 3.5Z" />
      <path d="M18.5 16.5l.7 2 2 .7-2 .7-.7 2-.7-2-2-.7 2-.7.7-2Z" />
    </>
  ),
  image: (
    <>
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <circle cx="9" cy="10" r="1.6" />
      <path d="m4 18 5-5 3.5 3.5L16 13l4 4" />
    </>
  ),
};

interface IconProps extends Omit<SVGProps<SVGSVGElement>, 'name'> {
  name: IconName;
  /** `sm` | `md` (default) | `lg` — maps to the `--ui-icon-*` tokens. */
  size?: 'sm' | 'md' | 'lg';
}

export function Icon({ name, size = 'md', className = '', ...rest }: IconProps) {
  const sizeClass = size === 'md' ? '' : ` icon-${size}`;
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
      className={`icon${sizeClass} ${className}`.trim()}
      {...rest}
    >
      {PATHS[name]}
    </svg>
  );
}
