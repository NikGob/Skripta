import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { initBackendUrl } from './api/client';
import App, { restoreTheme } from './App';
import './styles/theme.css';

async function bootstrap() {
  restoreTheme();
  // Resolve the real backend port from the Wails bridge before any request or EventSource starts.
  await initBackendUrl();
  const root = document.getElementById('root');
  if (!root) return;
  createRoot(root).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}

void bootstrap();
