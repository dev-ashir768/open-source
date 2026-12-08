type SidebarItem = {
  label: string;
  href: string;
};

type SidebarProps = {
  items: SidebarItem[];
  activeHref: string;
};

export function AppSidebar({ items, activeHref }: SidebarProps) {
  return (
    <aside style={{ width: 260, minHeight: "100vh", background: "#111827", color: "#fff" }}>
      <div style={{ padding: 20, fontWeight: 700 }}>Orio OMS</div>
      <nav>
        {items.map((item) => (
          <a
            key={item.href}
            href={item.href}
            style={{
              display: "block",
              padding: "12px 20px",
              background: item.href === activeHref ? "#1f2937" : "transparent",
            }}
          >
            {item.label}
          </a>
        ))}
      </nav>
    </aside>
  );
}
