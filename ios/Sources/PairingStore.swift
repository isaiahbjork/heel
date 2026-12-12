import Foundation
import Security

/// Hub pairing codes in the Keychain, one per hub (keyed by Bonjour name, else host:port).
/// This device only, available after first unlock. Never logged.
nonisolated enum PairingStore {
    private static let service = "com.example.go2app.hubcode"

    static func key(for a: HubAddress) -> String { a.name ?? "\(a.host):\(a.port)" }

    static func code(for a: HubAddress) -> String? {
        var q = base(key(for: a))
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var out: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let d = out as? Data else { return nil }
        return String(data: d, encoding: .utf8)
    }

    static func save(_ code: String, for a: HubAddress) {
        let q = base(key(for: a))
        SecItemDelete(q as CFDictionary)
        var add = q
        add[kSecValueData as String] = Data(code.utf8)
        add[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        SecItemAdd(add as CFDictionary, nil)
    }

    static func remove(for a: HubAddress) {
        SecItemDelete(base(key(for: a)) as CFDictionary)
    }

    private static func base(_ account: String) -> [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: service,
         kSecAttrAccount as String: account]
    }
}
