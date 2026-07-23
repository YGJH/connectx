use crate::game::ConnectX;

/// A single MCTS tree node stored in the arena `Vec<Node>` and referenced by index.
/// `value_sum` accumulates backpropagated values from the perspective of the player
/// to move **at this node**.
pub(crate) struct Node {
    pub state: ConnectX,
    pub prior: f32,
    pub visit_count: u32,
    pub value_sum: f32,
    pub children: Vec<usize>,
    pub parent: Option<usize>,
    pub action_taken: Option<usize>,
    pub is_terminal: bool,
    /// Value from THIS node's to-move perspective when `is_terminal` (else unused).
    pub terminal_value: f32,
    pub is_expanded: bool,
}

impl Node {
    pub fn new_root(state: ConnectX) -> Node {
        Node {
            state,
            prior: 0.0,
            visit_count: 0,
            value_sum: 0.0,
            children: Vec::new(),
            parent: None,
            action_taken: None,
            is_terminal: false,
            terminal_value: 0.0,
            is_expanded: false,
        }
    }

    pub fn new_child(
        state: ConnectX,
        prior: f32,
        parent: usize,
        action: usize,
        is_terminal: bool,
        terminal_value: f32,
    ) -> Node {
        Node {
            state,
            prior,
            visit_count: 0,
            value_sum: 0.0,
            children: Vec::new(),
            parent: Some(parent),
            action_taken: Some(action),
            is_terminal,
            terminal_value,
            is_expanded: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_root_is_unexpanded_and_parentless() {
        let g = ConnectX::new(6, 7, 4).unwrap();
        let n = Node::new_root(g.clone());
        assert_eq!(n.visit_count, 0);
        assert_eq!(n.value_sum, 0.0);
        assert!(n.children.is_empty());
        assert_eq!(n.parent, None);
        assert_eq!(n.action_taken, None);
        assert!(!n.is_terminal);
        assert!(!n.is_expanded);
        assert_eq!(n.prior, 0.0);
    }

    #[test]
    fn new_child_records_edge_metadata() {
        let g = ConnectX::new(6, 7, 4).unwrap();
        let c = Node::new_child(g.clone(), 0.25, 7, 3, true, -1.0);
        assert_eq!(c.prior, 0.25);
        assert_eq!(c.parent, Some(7));
        assert_eq!(c.action_taken, Some(3));
        assert!(c.is_terminal);
        assert_eq!(c.terminal_value, -1.0);
        assert!(!c.is_expanded);
        assert_eq!(c.visit_count, 0);
    }
}
