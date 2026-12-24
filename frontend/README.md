# Neural Link atlas

The frontend lives in **../backend/dashboard**. Both the FastAPI application and the self-contained export use those exact files. Edit the HTML, CSS or JS there and reload the page. No CDN, bundler or JS package installation is required.

Run **Start-BrainAI.cmd** from the project root. With Node 20 or later, run **npm test** here to exercise the mesh, projections, chart computations and script consistency. **npm run build** creates a copy in dist for a web server on the same origin as the API. The optional dev command redirects port 5173 to the running Python server. Docker uses an nginx reverse proxy, preserving the WebSocket path.

Run backend/export_replay.py after frontend changes to rebuild the offline file.

The mesh source and conversion script are in ../tools. Vendor notices and mesh license are in ../backend/dashboard/vendor.
