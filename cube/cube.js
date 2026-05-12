/**
 * Cube.js configuration for the BI platform.
 * Uses DuckDB as the data source, restricted to gold schema only.
 */
module.exports = {
  dbType: 'duckdb',
  driverFactory: () => ({
    type: 'duckdb',
    database: process.env.CUBEJS_DB_DUCKDB_DATABASE_PATH || '/cube/conf/data/warehouse.duckdb',
  }),
  telemetry: false,
  devServer: process.env.CUBEJS_DEV_MODE === 'true',
  apiSecret: process.env.CUBEJS_API_SECRET || 'local-dev-secret',
  scheduledRefreshTimer: false,
  orchestratorOptions: {
    queryCacheOptions: {
      refreshKeyRenewalThreshold: 300,
    },
  },
};
