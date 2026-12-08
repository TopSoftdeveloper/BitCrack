#ifndef _PROGRESS_CRYPT_H
#define _PROGRESS_CRYPT_H

#include <map>
#include <string>

// Position fields (start, next, end, nextN, endN, queueN) are secret.
// "found" is not. It is a sealed result covered by the file hash.
bool progressIsSecretField(const std::string &key);

// enc1: + hex(16-byte IV || ciphertext). Empty string if encryption fails.
std::string progressEncrypt(const std::string &plain);

// False when the value is not enc1 ciphertext or the hex is truncated.
bool progressDecrypt(const std::string &stored, std::string &plain);

// HMAC-SHA256 hex of the other lines, sorted by key. The "hash" entry is skipped.
std::string progressFileHash(const std::map<std::string, std::string> &fields);

bool progressHashMatches(const std::map<std::string, std::string> &fields, const std::string &hashHex);

// Skip blank lines. Keys are lowercased and both sides are trimmed of spaces.
bool progressLoadFile(const std::string &path, std::map<std::string, std::string> &fields, std::string &err);

#endif
