use laravel::db::Transaction;

/// One row per version in the store, with its manifest as it was imported.
pub async fn migrate(tx: &mut Transaction<'_>) -> laravel::Result<()> {
    tx.schema()
        .create("onyx_model_versions", |table| {
            table.id();
            table.string("model").length(64);
            table.string("version").length(64);
            table.string("task").length(16);
            table.char("sha256").length(64);
            table.big_integer("size");
            table.text("manifest");
            table.timestamp("created_at").use_current();
            table.unique(["model", "version"]);
        })
        .await
}
