/**
 * Last line of defence against a blank page.
 *
 * Without a boundary, one exception while rendering unmounts the whole React
 * tree and the browser shows an empty white page. With one, the failure is
 * contained and the user gets a readable message and a way forward.
 */

import { Component } from 'react';
import type { ErrorInfo, ReactNode } from 'react';

interface Props {
  children: ReactNode;
  /** When this value changes (e.g. the route), a previous error is cleared. */
  resetKey?: string;
  /** Used inside the page shell, where the header and navigation are still on screen. */
  inline?: boolean;
}

interface State {
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('Unhandled UI error:', error, info.componentStack);
  }

  componentDidUpdate(previous: Props) {
    if (this.state.error && previous.resetKey !== this.props.resetKey) {
      this.setState({ error: null });
    }
  }

  render() {
    if (!this.state.error) return this.props.children;

    return (
      <div className="container page">
        <div className="card empty-state" role="alert">
          <h1>Something went wrong</h1>
          <p className="text-secondary">
            {this.props.inline
              ? 'This page hit an unexpected error and could not be displayed. The rest of the application is unaffected.'
              : 'The application hit an unexpected error and could not be displayed.'}
          </p>
          <p className="text-xs text-tertiary mono">{this.state.error.message}</p>
          <div className="row" style={{ justifyContent: 'center' }}>
            <button type="button" className="btn btn-primary" onClick={() => window.location.reload()}>
              Reload the page
            </button>
            <a className="btn btn-secondary" href="/">
              Back to the dashboard
            </a>
          </div>
        </div>
      </div>
    );
  }
}
