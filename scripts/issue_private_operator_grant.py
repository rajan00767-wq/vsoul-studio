"""Issue a short-lived, exact-job private browser grant from the local CLI."""
import argparse

from api.private_operator import SCOPES, issue_grant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id", help="Canonical UUID of one private job")
    parser.add_argument("--operator", required=True, help="Operator identity for the audit record")
    parser.add_argument("--scope", action="append", choices=sorted(SCOPES), required=True,
                        help="Grant only the scopes needed; repeat for multiple scopes")
    parser.add_argument("--ttl", type=int, default=1800, help="Grant lifetime in seconds (maximum 7200)")
    args = parser.parse_args()
    print(issue_grant(args.job_id, args.scope, operator=args.operator, ttl_seconds=args.ttl))


if __name__ == "__main__":
    main()
