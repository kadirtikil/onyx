use laravel::db::Transaction;

/// One row per model: which version runs, and whether the model is on. A NULL `active_version` means the highest
/// registered version runs.
pub async fn migrate(tx: &mut Transaction<'_>) -> laravel::Result<()> {
    tx.schema()
        .create("onyx_models", |table| {
            table.id();
            table.string("name").length(64).unique();
            table.string("active_version").length(64).nullable();
            table.boolean("enabled").default(true);
            table.timestamp("updated_at").use_current();
        })
        .await
}
