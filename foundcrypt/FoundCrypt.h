#ifndef _FOUND_CRYPT_H
#define _FOUND_CRYPT_H

#include <string>

// found1: + hex(ephemeral public key || nonce || mac || ciphertext).
// Empty when encryption fails. The search binary can seal and cannot open.
std::string foundSeal(const std::string &plain);

#ifdef FOUND_HAS_SECRET
// False when the line is not found1 ciphertext or the authenticator does not match.
// plain is left empty on failure.
bool foundOpen(const std::string &stored, std::string &plain);
#endif

#endif
