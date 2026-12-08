import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: "class",
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          50: "#eef3f9",
          100: "#d6e2f0",
          200: "#afc5e1",
          500: "#244c7e",
          700: "#142e52",
          800: "#0d1f3a",
          900: "#081427",
          950: "#040b17",
        },
      },
    },
  },
  plugins: [],
};

export default config;
