//! Optimal sorting networks (4 / 8 / 16 inputs).

/// The comparator lists are macros to guarantee unrolling.
macro_rules! as_array { ($($t:tt)*) => { [$($t)*] } }
macro_rules! run_net { ($c:ident $a:ident $(($i:literal, $j:literal)),*) => {{ $($c($a, $i, $j);)* }} }
macro_rules! net4_list { ($f:ident $($a:tt)*) => { $f!($($a)* (0, 2), (1, 3), (0, 1), (2, 3), (1, 2)) } }
pub const NET4: [(usize, usize); 5] = net4_list!(as_array);
macro_rules! net8_list { ($f:ident $($a:tt)*) => { $f!($($a)* (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7), (0, 1), (2, 3),
    (4, 5), (6, 7), (2, 4), (3, 5), (1, 4), (3, 6), (1, 2), (3, 4), (5, 6)) } }
pub const NET8: [(usize, usize); 19] = net8_list!(as_array);
macro_rules! net16_list { ($f:ident $($a:tt)*) => { $f!($($a)* (0, 13), (1, 12), (2, 15), (3, 14), (4, 8), (5, 6), (7, 11), (9, 10),
    (0, 5), (1, 7), (2, 9), (3, 4), (6, 13), (8, 14), (10, 15), (11, 12),
    (0, 1), (2, 3), (4, 5), (6, 8), (7, 9), (10, 11), (12, 13), (14, 15),
    (0, 2), (1, 3), (4, 10), (5, 11), (6, 7), (8, 9), (12, 14), (13, 15),
    (1, 2), (3, 12), (4, 6), (5, 7), (8, 10), (9, 11), (13, 14),
    (1, 4), (2, 6), (5, 8), (7, 10), (9, 13), (11, 14),
    (2, 4), (3, 6), (9, 12), (11, 13),
    (3, 5), (6, 8), (7, 9), (10, 12),
    (3, 4), (5, 6), (7, 8), (9, 10), (11, 12),
    (6, 7), (8, 9)) } }
pub const NET16: [(usize, usize); 60] = net16_list!(as_array);
