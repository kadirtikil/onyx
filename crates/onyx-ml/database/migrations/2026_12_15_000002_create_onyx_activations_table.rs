use laravel::db::Transaction;

/// The audit trail of activations and rollbacks. Replaying it gives the stack `rollback` pops from.
pub async fn migrate(tx: &mut Transaction<'_>) -> laravel::Result<()> {
    tx.schema()
        .create("onyx_activations", |table| {
            table.id();
            table.string("model").length(64).index();
            table.string("kind").length(16);
            table.string("from_version").length(64).nullable();
            table.string("to_version").length(64);
            table.timestamp("created_at").use_current();
        })
        .await
}
