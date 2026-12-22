// The API's CSRF guard compares Origin with Host for mutating requests. The
// development proxy must therefore retain the browser-facing local authority.
export const VITE_API_PROXY_CHANGE_ORIGIN = false;
