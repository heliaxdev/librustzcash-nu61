//! Importing notes whose witnesses come from an external indexer.
//!
//! The stock sync path only learns a note's commitment-tree position by
//! *scanning* every block and rebuilding the tree locally. When an indexer
//! already holds the full note-commitment tree and can hand us a note's
//! authentication path directly, we want to drop that note straight into the
//! wallet — position, witness and all — without scanning.
//!
//! [`insert_witness`] reconstructs the minimal shard/cap state for a single
//! note from its authentication path and registers a checkpoint at the anchor,
//! so the standard spend path (`witness_at_checkpoint_id`) produces the right
//! witness with no other changes.

use std::collections::BTreeMap;

use incrementalmerkletree::{Address, Level, Position};
use shardtree::{
    error::{InsertionError, ShardTreeError},
    store::ShardStore,
    LocatedPrunableTree, PrunableTree, RetentionFlags, ShardTree, Tree,
};
use zcash_client_backend::data_api::WalletCommitmentTrees;
use zcash_primitives::transaction::TxId;
use zcash_protocol::consensus::{self, BlockHeight};
use zip32::Scope;

use crate::{error::Error, AccountId, MemoryWalletDb, ReceivedNote};

impl<P: consensus::Parameters> MemoryWalletDb<P> {
    /// Import a Sapling note discovered by trial-decryption against indexer-served
    /// outputs, together with its authentication path from the indexer, making it
    /// immediately spendable without scanning. `auth_path` is leaf-level-first;
    /// `anchor_position` is the rightmost leaf position at `anchor_height`.
    #[allow(clippy::too_many_arguments)]
    pub fn import_witnessed_sapling_note(
        &mut self,
        account_id: AccountId,
        txid: TxId,
        output_index: u32,
        note: sapling::Note,
        nf: sapling::Nullifier,
        is_change: bool,
        scope: Scope,
        position: Position,
        auth_path: &[sapling::Node],
        anchor_height: BlockHeight,
        anchor_position: Position,
    ) -> Result<(), Error> {
        let leaf = sapling::Node::from_cmu(&note.cmu());
        self.received_notes
            .insert_received_note(ReceivedNote::from_sapling_witnessed(
                account_id,
                txid,
                output_index,
                note,
                nf,
                is_change,
                scope,
                position,
            ));
        self.with_sapling_tree_mut(|tree| {
            insert_witness(tree, position, leaf, auth_path, anchor_height, anchor_position)
        })?;
        Ok(())
    }

    /// Import an Orchard note discovered by trial-decryption against indexer-served
    /// outputs, together with its authentication path, making it immediately
    /// spendable without scanning.
    #[cfg(feature = "orchard")]
    #[allow(clippy::too_many_arguments)]
    pub fn import_witnessed_orchard_note(
        &mut self,
        account_id: AccountId,
        txid: TxId,
        action_index: u32,
        note: orchard::Note,
        nf: orchard::note::Nullifier,
        is_change: bool,
        scope: Scope,
        position: Position,
        auth_path: &[orchard::tree::MerkleHashOrchard],
        anchor_height: BlockHeight,
        anchor_position: Position,
    ) -> Result<(), Error> {
        let cmx = orchard::note::ExtractedNoteCommitment::from(note.commitment());
        let leaf = orchard::tree::MerkleHashOrchard::from_cmx(&cmx);
        self.received_notes
            .insert_received_note(ReceivedNote::from_orchard_witnessed(
                account_id,
                txid,
                action_index,
                note,
                nf,
                is_change,
                scope,
                position,
            ));
        self.with_orchard_tree_mut(|tree| {
            insert_witness(tree, position, leaf, auth_path, anchor_height, anchor_position)
        })?;
        Ok(())
    }
}

/// Inject a single note and its authentication path into `tree`, and register a
/// checkpoint `anchor_id` whose frontier sits at `anchor_position`.
///
/// `auth_path` is the note's authentication path as produced by
/// [`ShardTree::witness_at_checkpoint_id`]: leaf level first, one sibling per
/// level up to the tree depth. After this call,
/// `tree.witness_at_checkpoint_id(position, &anchor_id)` reproduces that path
/// and `tree.root_at_checkpoint_id(&anchor_id)` reproduces the anchor root.
pub fn insert_witness<S, const DEPTH: u8, const SHARD_HEIGHT: u8>(
    tree: &mut ShardTree<S, DEPTH, SHARD_HEIGHT>,
    position: Position,
    leaf: S::H,
    auth_path: &[S::H],
    anchor_id: S::CheckpointId,
    anchor_position: Position,
) -> Result<(), ShardTreeError<S::Error>>
where
    S: ShardStore,
    S::H: Clone + PartialEq + incrementalmerkletree::Hashable,
    S::CheckpointId: Clone + Ord + std::fmt::Debug,
{
    // Build the spine from the leaf up: the note is `Marked` (its witness must
    // survive pruning); each path sibling is an opaque subtree root at its
    // level, so it is an `Ephemeral` leaf node carrying just that hash.
    let pos = u64::from(position);
    let mut node: PrunableTree<S::H> = Tree::leaf((leaf, RetentionFlags::MARKED));
    for (level, sibling) in auth_path.iter().enumerate() {
        let sib: PrunableTree<S::H> = Tree::leaf((sibling.clone(), RetentionFlags::EPHEMERAL));
        node = if (pos >> level) & 1 == 1 {
            Tree::parent(None, sib, node)
        } else {
            Tree::parent(None, node, sib)
        };
    }

    let root_addr = Address::from_parts(Level::from(auth_path.len() as u8), 0);
    let located = LocatedPrunableTree::from_parts(root_addr, node)
        .map_err(|addr| ShardTreeError::Insert(InsertionError::NotContained(addr)))?;

    let mut checkpoints = BTreeMap::new();
    checkpoints.insert(anchor_id, anchor_position);
    tree.insert_tree(located, checkpoints)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use incrementalmerkletree::Retention;
    use shardtree::store::memory::MemoryShardStore;

    // A valid Sapling tree node from a small field element.
    fn node(i: u8) -> sapling::Node {
        let mut b = [0u8; 32];
        b[0] = i;
        sapling::Node::from_bytes(b).unwrap()
    }

    /// A witness extracted from a real tree, then injected into a fresh tree,
    /// must reproduce the same authentication path AND the same anchor root.
    #[test]
    fn injected_witness_reproduces_path_and_anchor() {
        type Store = MemoryShardStore<sapling::Node, u32>;
        const DEPTH: u8 = 32;
        const SHARD: u8 = 16;

        let leaves: Vec<sapling::Node> = (1..=8u8).map(node).collect();

        // Reference tree: append all leaves, checkpoint at id 7 (position 7).
        let mut reference: ShardTree<Store, DEPTH, SHARD> =
            ShardTree::new(MemoryShardStore::empty(), 100);
        reference
            .batch_insert(
                Position::from(0),
                leaves.iter().map(|n| (*n, Retention::Marked)),
            )
            .unwrap();
        reference.checkpoint(7u32).unwrap();

        let target = Position::from(3);
        let want_path = reference
            .witness_at_checkpoint_id(target, &7u32)
            .unwrap()
            .expect("reference witness");
        let want_root = reference
            .root_at_checkpoint_id(&7u32)
            .unwrap()
            .expect("reference root");

        // Fresh tree: inject just that note + its path.
        let mut fresh: ShardTree<Store, DEPTH, SHARD> =
            ShardTree::new(MemoryShardStore::empty(), 100);
        insert_witness(
            &mut fresh,
            target,
            leaves[3],
            want_path.path_elems(),
            7u32,
            Position::from(7),
        )
        .unwrap();

        let got_path = fresh
            .witness_at_checkpoint_id(target, &7u32)
            .unwrap()
            .expect("injected witness");
        assert_eq!(
            got_path.path_elems(),
            want_path.path_elems(),
            "injected path must match the original witness"
        );

        let got_root = fresh
            .root_at_checkpoint_id(&7u32)
            .unwrap()
            .expect("injected root");
        assert_eq!(
            got_root, want_root,
            "injected tree must reproduce the anchor root"
        );
    }
}
