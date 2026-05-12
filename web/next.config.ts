import type { NextConfig } from "next";

const config: NextConfig = {
  output: "standalone",
  async rewrites() {
    return [
      {
        source: "/api/stream/:path*",
        destination: `${process.env.API_URL || "http://localhost:8000"}/api/stream/:path*`,
      },
    ];
  },
};

export default config;
