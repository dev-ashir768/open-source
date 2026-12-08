import { AppSidebar } from "./components/AppSidebar";

const NAV_ITEMS = [
  { label: "Dashboard", href: "/" },
  { label: "Orders", href: "/orders" },
  { label: "Inventory", href: "/inventory" },
  { label: "Settings", href: "/settings" },
];

export default function App() {
  return (
    <div style={{ display: "flex" }}>
      <AppSidebar items={NAV_ITEMS} activeHref="/" />
      <main style={{ flex: 1, padding: 24 }}>
        <h1>Dashboard</h1>
      </main>
    </div>
  );
}
